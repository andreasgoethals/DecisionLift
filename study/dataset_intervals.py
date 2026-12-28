"""Per-dataset uncertainty intervals for A1 and A3, computed locally from the sealed stores.

Mirrors the A2 meaning-swap intervals (2,000 percentile-bootstrap draws, seed 0, units
resampled within one dataset; `decisionlift.evaluations.A.dataset_intervals` holds the rules).
One resumable result per dataset is written atomically to
`output/A/<A1|A3>/results/dataset_intervals/<cohort key>/<dataset>.json`; a finished dataset
with the same identity is skipped. Every published point estimate is recomputed and must equal
the export exactly before a dataset result is written. `--collect` replaces the combined
`dataset_intervals.csv` with the matches for one export, seed and draw count. If none match,
the CSV contains only its column names. A published table requires complete default-plan coverage.

    python -m study.dataset_intervals --experiment A1 --workers 6
    python -m study.dataset_intervals --experiment A3 --workers 6
    python -m study.dataset_intervals --experiment A1 --collect
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from decisionlift.api import digest, paths, run_identity, write_json
from decisionlift.evaluations.A import dataset_intervals as rules

EXPERIMENTS = ("A1", "A3")
COHORT = "open_weight"
MAX_WORKERS = 12
COLUMNS = ["experiment", "dataset", "provider", "kind", "arm", "feature_set", "metric", "value", "lower",
           "upper", "level", "method", "unit", "resamples", "seed", "units", "undefined_draws"]


def output_dir(experiment: str, cohort: str = COHORT) -> Path:
    from decisionlift.evaluations.common.cohorts import cohort_key

    return paths.results_dir("dataset_intervals", cohort_key(cohort), phase=experiment)


def _a1_source(cohort):
    from decisionlift.api import load_catalog, selected_entries
    from decisionlift.evaluations.A import comparison_report as report

    cfg = report.report_config(cohort)
    result, receipt = report.read_report(cfg, allow_previous_roster=True)
    if not str(receipt.get("status", "")).startswith("verified"):
        raise SystemExit(f"A1 export is not verified: {receipt.get('status')}")
    entries = {e["id"]: e for e in selected_entries(load_catalog(cfg["catalog"]), cfg)}
    datasets = sorted(set(result.table("output_shape").dataset_id))
    return cfg, result, receipt, entries, datasets


def _a3_source(cohort):
    frames, receipt, bodies = rules.geometry_bodies(cohort)
    return frames, receipt, bodies, sorted(bodies)


def datasets(experiment: str, cohort: str = COHORT) -> tuple[list[str], str]:
    """The export's datasets and its SHA-256."""
    if experiment == "A1":
        _, _, receipt, _, names = _a1_source(cohort)
    else:
        _, receipt, _, names = _a3_source(cohort)
    return names, receipt["sha256"]


def identity(experiment, dataset, export_sha256, resamples, seed) -> str:
    return digest({"experiment": experiment, "dataset": dataset, "export_sha256": export_sha256,
                   "resamples": resamples, "seed": seed, "rules_version": rules.VERSION})


def done(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return False
    return body.get("identity") == expected and body.get("complete") is True


def compute(experiment: str, dataset: str, *, cohort: str = COHORT, resamples: int = rules.RESAMPLES,
            seed: int = rules.SEED) -> Path:
    """Compute, verify and atomically write one dataset; skip it when already current."""
    started = time.monotonic()
    if experiment == "A1":
        cfg, result, receipt, entries, _ = _a1_source(cohort)
        tables = {t: (lambda f: f[f.dataset_id.eq(dataset)])(result.table(t))
                  for t in ("output_shape", "loo_consensus", "quality", "reliability", "distributions")}
        key = identity(experiment, dataset, receipt["sha256"], resamples, seed)
        target = output_dir(experiment, cohort) / f"{dataset}.json"
        if done(target, key):
            return target
        rows, checks = rules.a1_dataset(entries[dataset], cfg, tables, receipt, resamples=resamples, seed=seed)
    else:
        frames, receipt, bodies, _ = _a3_source(cohort)
        key = identity(experiment, dataset, receipt["sha256"], resamples, seed)
        target = output_dir(experiment, cohort) / f"{dataset}.json"
        if done(target, key):
            return target
        comparisons, references = frames["comparisons"], frames["encoder_references"]
        rows, checks = rules.a3_dataset(dataset, bodies[dataset], comparisons[comparisons.dataset.eq(dataset)],
                                        references[references.dataset.eq(dataset)],
                                        resamples=resamples, seed=seed)
    failed = [c for c in checks if not c["equal"]]
    if failed or not checks:
        raise ValueError(f"{experiment}/{dataset}: recomputed point estimates differ from the export: {failed[:3]}")
    write_json(target, {"identity": key, "complete": True, "experiment": experiment, "dataset": dataset,
                        "cohort": cohort, "export_sha256": receipt["sha256"], "resamples": resamples,
                        "seed": seed, "rules_version": rules.VERSION, "seconds": round(time.monotonic() - started, 1),
                        "run": run_identity(experiment), "checks": checks, "rows": rows})
    return target


def _rows(experiment, cohort, names, sha, resamples, seed):
    """The CSV and publication path accept the same evidence for the selected plan."""
    folder = output_dir(experiment, cohort)
    rows, missing = [], []
    for name in names:
        path = folder / f"{name}.json"
        body = json.loads(path.read_bytes()) if path.is_file() else {}
        key = identity(experiment, name, sha, resamples, seed)
        if (body.get("identity") != key or body.get("export_sha256") != sha
                or body.get("complete") is not True or not body.get("rows")):
            missing.append(name)
            continue
        if (body.get("rules_version") != rules.VERSION or body.get("resamples") != resamples
                or body.get("seed") != seed or body.get("experiment") != experiment
                or body.get("dataset") != name or body.get("cohort") != cohort
                or not body.get("checks") or any(item.get("equal") is not True for item in body["checks"])
                or any(row.get("experiment") != experiment or row.get("dataset") != name
                       or row.get("resamples") != resamples or row.get("seed") != seed for row in body["rows"])):
            raise ValueError(f"Inconsistent interval evidence for {experiment}/{name}")
        rows.extend(body["rows"])
    table = pd.DataFrame(rows, columns=COLUMNS)
    if table.duplicated(["kind", "provider", "dataset", "arm", "feature_set", "metric"]).any():
        raise ValueError("Duplicate interval estimate")
    return table, missing


def collect(experiment: str, cohort: str = COHORT, *, resamples: int = rules.RESAMPLES,
            seed: int = rules.SEED) -> pd.DataFrame:
    """Combine only completed, matching datasets and replace a stale CSV even with zero matches."""
    from decisionlift.api import atomic_output

    names, sha = datasets(experiment, cohort)
    table, missing = _rows(experiment, cohort, names, sha, resamples, seed)
    with atomic_output(output_dir(experiment, cohort) / "dataset_intervals.csv") as temporary:
        table.to_csv(temporary, index=False)
    table.attrs["missing_datasets"] = missing
    return table


def verified_intervals(experiment: str, receipt: dict, cohort: str = COHORT) -> pd.DataFrame:
    """Read per-dataset receipts only for the exact export and default resampling plan."""
    sha = receipt.get("sha256")
    if not sha:
        return pd.DataFrame(columns=COLUMNS)
    names, current = datasets(experiment, cohort)
    if current != sha:
        raise ValueError(f"{experiment}: intervals require the current export")
    table, missing = _rows(experiment, cohort, names, sha, rules.RESAMPLES, rules.SEED)
    if missing:
        raise ValueError(f"{experiment}: missing, empty or stale interval evidence for {', '.join(missing)}")
    return table


def read_intervals(experiment: str, cohort: str = COHORT) -> pd.DataFrame:
    """The collected interval table (empty, with the columns, before any dataset is finished)."""
    path = output_dir(experiment, cohort) / "dataset_intervals.csv"
    return pd.read_csv(path) if path.is_file() else pd.DataFrame(columns=COLUMNS)


def coverage(table: pd.DataFrame) -> pd.DataFrame:
    """Per arm and metric: cells, cells with an interval, and cells without one."""
    if table.empty:
        return pd.DataFrame(columns=["arm", "metric", "cells", "with_interval", "without_interval"])
    has = table.lower.notna() & table.upper.notna()
    out = (table.assign(has=has).groupby(["arm", "metric"], dropna=False)
           .agg(cells=("has", "size"), with_interval=("has", "sum")).reset_index())
    return out.assign(without_interval=out.cells - out.with_interval)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    parser.add_argument("--cohort", default=COHORT)
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resamples", type=int, default=rules.RESAMPLES)
    parser.add_argument("--seed", type=int, default=rules.SEED)
    parser.add_argument("--collect", action="store_true", help="only combine the finished datasets")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= MAX_WORKERS:
        parser.error(f"--workers must be between 1 and {MAX_WORKERS}")
    if args.resamples < 1 or args.seed < 0:
        parser.error("Use positive resamples and a nonnegative seed")
    if not args.collect:
        names, _ = datasets(args.experiment, args.cohort)
        selected = [n for n in names if not args.datasets or n in args.datasets]
        failures = []
        with ProcessPoolExecutor(max_workers=min(args.workers, len(selected) or 1)) as pool:
            futures = {pool.submit(compute, args.experiment, name, cohort=args.cohort, resamples=args.resamples,
                                   seed=args.seed): name for name in selected}
            for future in as_completed(futures):
                try:
                    print(f"{time.strftime('%H:%M:%S')} done {future.result()}", flush=True)
                except Exception as error:  # report every dataset, then fail
                    failures.append(futures[future])
                    print(f"{time.strftime('%H:%M:%S')} FAILED {futures[future]}: {error!r}", flush=True)
        if failures:
            raise SystemExit(f"Failed datasets: {failures}")
    table = collect(args.experiment, args.cohort, resamples=args.resamples, seed=args.seed)
    print(coverage(table).to_string(index=False))
    print("missing datasets:", table.attrs["missing_datasets"])


if __name__ == "__main__":
    main()
