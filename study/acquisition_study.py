"""B6.2 transfer and allocation. Verified companion to the original B1 and B6 exports.

Run prepare and replay once for each dataset, then collect once for the study.
The tables stage needs only the B6 measurements and prepared input tables.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.api import analysis_entries, digest, file_sha256, load_yaml, run_identity
from decisionlift.api import dataset as registry_dataset
from decisionlift.evaluations.common import study_export
from decisionlift.evaluations.common.acquisition import registered_regressor
from decisionlift.evaluations.common.acquisition_replay import PERCENTAGES
from decisionlift.evaluations.common.gains import task_family
from study import group_b_export
from study.acquisition_data import FOLDS, VIEWS, Panel, prepare
from study.acquisition_levels import LEVEL_TABLES, acquisition_levels
from study.acquisition_policies import (
    CPU_RULES,
    DRAWS,
    N_RESAMPLES,
    PRIMARY_BUDGET,
    SEED,
    SENSITIVITY,
    replay_dataset,
    summarise,
)

SCHEMA = "decisionlift.b6.acquisition.v1"
RAW = ("budget_folds", "ranking_folds")
TABLES = (*RAW, "budget_summary", "dataset_curves", "dataset_quintiles")
_ORIGINAL = {
    "version": 1, "primary": ["joint", "ridge", PRIMARY_BUDGET], "views": list(VIEWS),
    "seed": SEED, "draws": DRAWS, "bootstrap": N_RESAMPLES, "budgets": list(PERCENTAGES),
    "row_target": "median_paid_provider_loss_reduction_scaled_by_log_classes_or_training_variance",
    "cache": "outer_train_only", "training": "leave_dataset_out_per_predictor_task_family_and_view",
    "selectors": list(CPU_RULES), "columns": "single_omission_in_separate_view",
    "dataset_order": "leave_pair_out_with_same_task_breakdown", "dataset_error": "leave_one_out",
}


PROTOCOL = {
    **_ORIGINAL, "version": 2, "controls": ["coverage", "ridge_rank"],
    "rank_weight": "within_fold_average_rank_among_paid_rows",
}


def _protocol(stage):
    # The transfer tables do not depend on the added allocation controls.
    return _ORIGINAL if stage == "transfer" or stage == "rows" or stage == "rows_causilo_1_5" else PROTOCOL


def _rows(selector):
    return "rows_v2" if selector is None else f"rows_v2_{selector}"


def measured_panel():
    main = load_yaml("B1")
    datasets = {entry["id"]: registry_dataset(entry["id"]).meta.task_type
                for entry in analysis_entries(main)}
    frames, receipt = group_b_export.read("B1")
    if not frames:
        raise FileNotFoundError("Verified B1 measurements are required")
    return Panel.from_export(frames, receipt, providers=group_b_export.decision_roster(),
                             models=main["candidate_models"], datasets=datasets)


def report_path(kind="rows_v2"):
    base = group_b_export.export_path("B6")
    return base.with_name(f"b6_{kind}.{group_b_export.cohort_key(None)}.zip")


def _identity(stage, source, selector=None):
    return digest(dict(schema=SCHEMA, stage=stage, protocol=_protocol(stage), source=source,
                       selector=selector))


def _write(output, tables, stage, source, *, selector=None, dataset_id=None):
    target = study_export.write_export(
        output, tables, schema=SCHEMA, identity=_identity(stage, source, selector),
        origin=study_export.job_origin(), run=run_identity("B1", "B6"),
        extra=dict(study="B6", stage=stage, source_sha256=source, protocol=_protocol(stage),
                   additional_selector=selector, dataset_id=dataset_id))
    print(target.name, file_sha256(target), {k: len(v) for k, v in tables.items()}, flush=True)


def _read(target, stage, names, source, selector=None):
    table, receipt = study_export.read_export(
        target, schema=SCHEMA, tables=names, identity=_identity(stage, source, selector))
    if (not table or receipt["stage"] != stage or receipt["source_sha256"] != source
            or receipt["protocol"] != _protocol(stage) or receipt["additional_selector"] != selector):
        raise ValueError(f"{target.name}: inconsistent acquisition receipt")
    return table, receipt


def read(*, selector=None):
    """Absence is explicit. Never show an estimate from another input edition."""
    data, receipts = {}, {}
    rows = _rows(selector)
    if not report_path(rows).exists():
        rows = "rows" if not selector else f"rows_{selector}"
    for kind, names, source in [("transfer", LEVEL_TABLES, "B6"), (rows, TABLES, "B1")]:
        target = report_path(kind)
        if target.is_file():
            inputs = group_b_export.export_path(source)
            if not inputs.is_file():
                raise FileNotFoundError(f"{kind}: missing underlying {source} export")
            tables, receipt = _read(target, kind, names, file_sha256(inputs),
                                    None if kind == "transfer" else selector)
            data.update(tables)
            receipts["transfer" if kind == "transfer" else "rows" + (f"_{selector}" if selector else "")] = receipt
    return data, receipts


def build_levels(output=None):
    frames, receipt = group_b_export.read("B6")
    if not frames:
        raise FileNotFoundError("Verified B6 measurements are required")
    tables = acquisition_levels(frames)
    _write(output or report_path("transfer"), tables, "transfer", receipt["sha256"])


def validate(panel, dataset, tables, *, extra=False):
    """Reconcile the exact panel and both endpoints before accepting a shard."""
    c, q = (tables[k] for k in RAW)
    task = panel.datasets[dataset]
    methods = ["random", "length", *CPU_RULES, *PROTOCOL["controls"]]
    if task_family(task) == "classification":
        methods.append("uncertainty")
    if extra:
        methods.extend(SENSITIVITY)
    keys = ["dataset_id", "task_type", "model_id", "provider", "view", "outer_fold", "strategy"]
    expected = pd.MultiIndex.from_product(
        [[dataset], [task], panel.models, panel.providers, VIEWS, FOLDS, methods, PERCENTAGES],
        names=[*keys, "budget"])
    actual = pd.MultiIndex.from_frame(c[[*keys, "budget"]])
    if not actual.is_unique or len(expected) != len(c) or len(expected.difference(actual)):
        raise ValueError(f"{dataset}: incomplete budget grid")
    if not (np.isfinite(c.select_dtypes("number")).all().all()
            and c.spent.between(0, c["limit"]).all()
            and c["limit"].eq(c.budget * c.full_requests // 100).all()
            and c.draws.eq(np.where(c.strategy.eq("random"), DRAWS, 1)).all()
            and c.augmented_rows.between(c.free_rows, c.rows).all()
            and c.training_requests.ge(0).all() and c.rows.gt(0).all()):
        raise ValueError(f"{dataset}: invalid budget or scores")
    intervals = c.sort_values("budget").groupby(keys, observed=True)[["spent", "augmented_rows"]].diff()
    if (intervals < -1e-10).any().any():
        raise ValueError("Non-nested acquisition")
    full = c.loc[c.budget.eq(100)]
    zero = c.loc[c.budget.eq(0)]
    if not (full.spent.eq(full.full_requests).all() and full.augmented_rows.eq(full.rows).all()
            and zero.augmented_rows.eq(zero.free_rows).all()
            and np.allclose(full.score, full.full, atol=1e-10, rtol=1e-8)):
        raise ValueError("Invalid warm-cache or full-coverage boundary")
    if not np.allclose(zero.spent, 0) or not np.allclose(
        zero.groupby(keys[:-1], observed=True).score.agg(lambda x: x.max() - x.min()), 0, atol=1e-10
    ):
        raise ValueError("Strategies disagree on the zero-cost cache")
    for r in full.itertuples():
        base = panel.endpoints[(dataset, r.model_id, r.outer_fold, "non_text", None)][2]
        arm = panel.endpoints[(dataset, r.model_id, r.outer_fold, r.view,
                               r.provider)][2]
        if not np.allclose([r.baseline, r.full], [base, arm], rtol=1e-8, atol=1e-10):
            raise ValueError("Full replay does not reproduce B1")
    covered = full[full.rows.gt(full.free_rows)]
    need = covered[keys].merge(pd.DataFrame({"quintile": range(1, 6)}), how="cross")
    idx = [*keys, "quintile"]
    bins = pd.MultiIndex.from_frame(q[idx])
    if (not bins.is_unique or len(bins) != len(need)
            or len(pd.MultiIndex.from_frame(need).difference(bins))
            or not np.isfinite(q.gain).all() or not q.eligible_rows.gt(0).all()):
        raise ValueError("Incomplete eligible-row ranking grid")


def _shard_path(workspace, dataset, selector):
    return Path(workspace) / f"{dataset}.v2.{selector or 'cpu'}.zip"


def run_shard(panel, dataset, workspace, *, selector=None, score_workers=1, extend=False):
    prior = None
    if extend:
        if selector:
            raise ValueError("Historic replay can only extend the CPU study")
        prior, _ = _read(report_path("rows"), "rows", TABLES, panel.b1_hash)
    extra = registered_regressor(selector) if selector else None
    if not 1 <= score_workers <= 8:
        raise ValueError("Allocate between one and eight scoring threads")
    with (ThreadPoolExecutor(max_workers=score_workers) if score_workers > 1 else nullcontext()) as pool:
        data = replay_dataset(panel, dataset, workspace, extra=extra, pool=pool, prior=prior)
    validate(panel, dataset, data, extra=bool(extra))
    output = _shard_path(workspace, dataset, selector)
    _write(output, data, "shard", panel.b1_hash, selector=selector, dataset_id=dataset)


def collect(panel, workspace, *, selector=None, output=None):
    groups = []
    for dataset in panel.datasets:
        tables, receipt = _read(_shard_path(workspace, dataset, selector), "shard", RAW,
                                panel.b1_hash, selector)
        if receipt["dataset_id"] != dataset:
            raise ValueError(f"{dataset}: wrong dataset in receipt")
        validate(panel, dataset, tables, extra=bool(selector))
        groups.append(tables)
    data = {k: pd.concat([frame[k] for frame in groups], ignore_index=True) for k in RAW}
    data.update(summarise(data["budget_folds"], data["ranking_folds"]))
    name = _rows(selector)
    _write(output or report_path(name), data, name, panel.b1_hash, selector=selector)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("tables", "prepare", "replay", "collect", "verify"))
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--index", type=int, help="Zero-based position in the sorted B1 dataset IDs")
    parser.add_argument("--selector", choices=("causilo_1_5",), help="Extra offline sensitivity")
    parser.add_argument("--extend", action="store_true", help="Reuse verified v1 random draws on replay")
    parser.add_argument("--score-workers", type=int, default=1, help="CPU threads for multiclass replay")
    args = parser.parse_args()
    if args.extend and args.stage != "replay":
        parser.error("--extend applies only to replay")
    if args.stage == "verify":
        _, receipts = read(selector=args.selector)
        if len(receipts) != 2:
            parser.error("Both transfer and row exports are required")
        if _rows(args.selector) not in {receipt["stage"] for receipt in receipts.values()}:
            parser.error("Only historical rows are present. Verify requires the extended replay.")
        for receipt in receipts.values():
            print(receipt["stage"], receipt["sha256"])
        return
    study_export.require_export_allocation("B6 acquisition")
    if args.stage == "tables":
        build_levels()
        return
    if not args.workspace:
        parser.error("A private workspace is required")
    panel = measured_panel()
    if args.stage == "collect":
        collect(panel, args.workspace, selector=args.selector)
        return
    if args.index is None or not 0 <= args.index < len(panel.datasets):
        parser.error("Select a valid --index")
    dataset = sorted(panel.datasets)[args.index]
    print(args.stage, dataset, panel.b1_hash, flush=True)
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        if args.stage == "prepare":
            print(prepare(panel, dataset, args.workspace), flush=True)
        else:
            run_shard(panel, dataset, args.workspace, selector=args.selector, score_workers=args.score_workers,
                      extend=args.extend)


if __name__ == "__main__":
    main()
