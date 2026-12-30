"""The native Group A score writer: score records from the verified A1, A2 and A3 exports.

A Group A experiment measures on the cluster and publishes one checksummed export per
experiment (`study_export`). This module is the ONE writer of Group A score records: a fresh
run and the migration of the historical exports (`decisionlift.results.migrate`, `decisionlift migrate`) both call
`convert_a1`, `convert_a2` and `convert_a3`, so a rerun reproduces the committed records
byte for byte apart from run-specific provenance.

Native record format (evaluation version 1):

* configurations hold per-dataset SUMMARIES only (one value per model, dataset and
  configuration); the export rows they summarise stay in the export, identified by its
  SHA-256 in `provenance.artifact_checksums` under its content-addressed bundle path
  `artifacts/evidence/sha256/<digest>`;
* `provenance.commit` is the 40-hex revision of the exporting job (for an export written
  before jobs recorded it: the revision recovered in `historical_sources.yaml`, marked
  `provenance.origin = historical_conversion`), `provenance.dirty` the job's recorded
  working-tree state (absent when the job did not record it);
* export schema names are the current `decisionlift.*` names (`study_export.canonical_schema`);
* A1 consensus agreement is leave-one-out over a fixed cohort, so its configuration key
  names that cohort and roster digest (`consensus/<cohort>-<digest>`): adding a model creates
  a new configuration instead of silently changing the existing values;
* per-dataset percentile-bootstrap intervals (`ci`) are computed from request-level data
  where it is part of the evidence (A2 meaning swap); fixed seeds make them reproducible.
"""
from __future__ import annotations

import re
from collections import defaultdict
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.core import registry
from decisionlift.core.utils.serialization import digest
from decisionlift.evaluations.common.study_export import canonical_schema
from decisionlift.results import store
from decisionlift.results.artifacts import evidence_key
from decisionlift.results.schema import (
    Component,
    Configuration,
    Cost,
    DatasetRef,
    Provenance,
    ScoreRecord,
)

# An export may reference several files. Collect only this invocation's paths.
_EVIDENCE: ContextVar[dict[str, Path] | None] = ContextVar("score_evidence", default=None)
#: Fixed seed and draws of the per-dataset request bootstrap.
INTERVAL = {"resamples": 2000, "seed": 0}


def _num(value):
    """A JSON number (None for missing); bools become 0/1."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not np.isfinite(value) else float(value)
    return None


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _evidence(checksum: str, path) -> dict[str, str]:
    """The `artifact_checksums` entry of one evidence file, remembering where it lives locally."""
    paths = _EVIDENCE.get()
    if path is not None and paths is not None:
        paths[checksum] = Path(path)
    return {evidence_key(checksum): checksum}


def assert_equal(name: str, original, rebuilt, results: list) -> None:
    """Exact equality (values, NaN positions, index and columns); records the outcome."""
    try:
        if isinstance(original, pd.DataFrame):
            pd.testing.assert_frame_equal(original, rebuilt, check_exact=True, check_dtype=False)
        elif isinstance(original, pd.Series):
            pd.testing.assert_series_equal(original, rebuilt, check_exact=True, check_dtype=False)
        elif isinstance(original, (float, np.floating)) and np.isnan(original):
            if not isinstance(rebuilt, (float, np.floating)) or not np.isnan(rebuilt):
                raise AssertionError(f"{original!r} != {rebuilt!r}")
        elif original != rebuilt:
            raise AssertionError(f"{original!r} != {rebuilt!r}")
    except AssertionError as exc:
        results.append({"check": name, "equal": False, "detail": str(exc)[:2000]})
        return
    shape = list(original.shape) if hasattr(original, "shape") else None
    results.append({"check": name, "equal": True, "shape": shape})


def _sort(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_index(axis=1)
    return frame.sort_index() if not isinstance(frame.index, pd.RangeIndex) else frame


def _source_evidence(evaluation: str, receipt: dict) -> dict:
    """Only attach audited facts to the original archive and its producing job."""
    from decisionlift.core.utils.config import load_yaml

    evidence = load_yaml("historical_sources")["exports"].get(receipt["sha256"], {})
    if evidence and (evidence["evaluation"], evidence["origin"]) != (evaluation, receipt.get("origin")):
        raise ValueError("Historical source evidence belongs to a different export job")
    return evidence


def export_provenance(evaluation: str, receipt: dict, versions: dict) -> Provenance:
    """Provenance of records converted from one verified export (never an unknown commit)."""
    run = receipt.get("run") or {}
    evidence = _source_evidence(evaluation, receipt)
    known_commit = evidence.get("export_commit") or evidence.get("dataset_compute_commit")
    if known_commit and run.get("commit") not in (None, known_commit):
        raise ValueError("Recorded Git revision differs from the native export evidence")
    commit = str(run.get("commit") or known_commit or "")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"{evaluation} export {receipt['sha256']} identifies no source commit; "
                         "record it in config/general/4_synthesis/historical_sources.yaml")
    source_versions = {key: evidence[key] for key in ("source_sha256", "dataset_compute_commit") if key in evidence}
    return Provenance(
        commit=commit,
        versions={**versions, "export_schema": canonical_schema(receipt["schema"]), **source_versions,
                  **{f"run:{k}": v for k, v in (run.get("versions") or {}).items()}},
        created=receipt["created_utc"], job_ids=[str(receipt.get("origin", "")).rpartition(":")[2]],
        artifact_checksums=_evidence(receipt["sha256"], receipt.get("path")),
        dirty=run["dirty"] if isinstance(run.get("dirty"), bool) else None,
        origin="historical_conversion" if evidence else "native")


class Builder:
    """Collects configurations per (kind, component, dataset) and builds score records."""

    def __init__(self, suite: str, evaluation: str, receipt: dict):
        self.suite, self.evaluation = suite, evaluation
        self.version = registry.evaluation(evaluation).version()
        self.provenance = export_provenance(evaluation, receipt, {evaluation: self.version})
        self.items: dict = defaultdict(list)

    def add(self, kind: str, component: str, dataset: str, configuration: Configuration) -> None:
        self.items[(kind, component, dataset)].append(configuration)

    def add_rows(self, kind, frame, arm, feature_set=None, *, component="provider", dataset="dataset_id", drop=()):
        """One configuration per row of a table with one row per component and dataset (and key)."""
        numeric = [c for c in frame.columns if _is_numeric(frame[c]) and c not in drop]
        for row in frame.to_dict("records"):
            self.add(kind, row[component], row[dataset], Configuration(
                arm=arm(row) if callable(arm) else arm, predictor=None,
                feature_set=feature_set(row) if callable(feature_set) else feature_set, status="ok",
                metrics={c: _num(row[c]) for c in numeric}))

    def records(self, cost: dict | None = None) -> list[ScoreRecord]:
        datasets = registry.datasets()
        out = []
        for (kind, component, dataset), configurations in sorted(self.items.items()):
            keys = [c.key for c in configurations]
            if len(set(keys)) != len(keys):
                duplicates = sorted({k for k in keys if keys.count(k) > 1}, key=str)[:5]
                raise ValueError(f"{self.evaluation}/{component}/{dataset}: duplicate configurations {duplicates}")
            plugin = registry.component(component)
            revision = registry.component_revision(plugin, required=True)
            revision_dataset = (datasets[dataset].meta.revision if dataset != store.ALL_DATASETS
                                else f"suite:{self.suite}")
            out.append(ScoreRecord(
                evaluation=self.evaluation, evaluation_version=self.version, suite=self.suite,
                component=Component(kind=kind, name=component, revision=revision),
                dataset=DatasetRef(name=dataset, revision=revision_dataset),
                configurations=tuple(configurations),
                cost=Cost(**(cost or {}).get(component, {})) if dataset == store.ALL_DATASETS else Cost(),
                provenance=self.provenance))
        return out


def _metric_configs(builder, frame, arm, feature_set, *, dataset_column="dataset_id", metric_column="metric",
                    value_column="value"):
    """Per-dataset summary configurations: one per (provider, dataset), metrics by name."""
    grouped = defaultdict(dict)
    for row in frame.to_dict("records"):
        grouped[(row["provider"], row[dataset_column])][row[metric_column]] = _num(row[value_column])
    for (provider, dataset), metrics in grouped.items():
        builder.add("decision", provider, dataset, Configuration(arm=arm, predictor=None, feature_set=feature_set,
                                                                 status="ok", metrics=metrics, per_fold=[], ci={}))


def consensus_arm(receipt: dict) -> str:
    """`consensus/<cohort>-<roster digest>`: the leave-one-out reference set of A1 agreement."""
    return f"consensus/{receipt['decision_cohort']}-{digest(receipt['decision_model_versions'])[:16]}"


def _stored(records, arm, feature_set=None, prefix=False):
    """Long table (provider, dataset_id, arm, metric, value) of stored summary configurations."""
    rows = [{"provider": r.component.name, "dataset_id": r.dataset.name, "arm": c.arm, "feature_set": c.feature_set,
             "metric": m, "value": v}
            for r in records for c in r.configurations
            if (c.arm.startswith(arm) if prefix else c.arm == arm) and (feature_set is None or c.feature_set == feature_set)
            for m, v in c.metrics.items()]
    return pd.DataFrame(rows, columns=["provider", "dataset_id", "arm", "feature_set", "metric", "value"]).assign(
        value=lambda t: pd.to_numeric(t.value))


def _panel_cost(row, *, historical_hardware=None):
    """Keep observed hours in the arm, but only pair verified whole-panel times with requests."""
    hours = _num(row.get("successful_gpu_hours"))
    rate = _num(row.get("gpu_hours_per_1000_requests"))
    count = _num(row.get("distinct_requests"))
    hardware = row.get("hardware", historical_hardware)
    measured = hours is not None and rate is not None and count is not None and count > 0
    return {"gpu_seconds": hours * 3600.0 if measured else None,
            "requests": None if count is None else int(count), "tokens": None,
            "hardware": hardware if measured and isinstance(hardware, str) else None}


def convert_a1(suite, checks: list) -> list[ScoreRecord]:
    from decisionlift.evaluations.A import comparison_report as report
    from decisionlift.evaluations.A import group_a
    from decisionlift.evaluations.common.cohorts import cohort_record

    cohort = getattr(suite, "campaign_cohort", None)
    roster = cohort_record(cohort)["decision_roster"]
    result, receipt = report.read_report(report.report_config(cohort), allow_previous_roster=True)
    if not receipt["status"].startswith("verified"):
        raise SystemExit(f"A1 export is not verified: {receipt['status']}")
    shape, loo = result.table("output_shape"), result.table("loo_consensus")
    quality, reliability = result.table("quality"), result.table("reliability")
    distributions, profile = result.table("distributions"), result.table("model_profile")
    builder = Builder(suite.name, "A1", receipt)

    consensus = consensus_arm(receipt)
    values = group_a.a1_profile_values(shape, loo, quality, reliability)
    _metric_configs(builder, values[values.metric.ne("consensus_agreement")], "profile", "joint")
    per_column = group_a.a1_dataset_values(shape, loo, pd.DataFrame(), mode="per_column")
    _metric_configs(builder, per_column[per_column.metric.ne("consensus_agreement")], "profile", "per_column")
    for mode, table in (("joint", values), ("per_column", per_column)):
        _metric_configs(builder, table[table.metric.eq("consensus_agreement")], consensus, mode)
    shift = group_a.mode_shift_by_dataset(shape).assign(metric="normalized_entropy_joint_minus_per_column")
    _metric_configs(builder, shift, "mode_shift", None)
    preference = group_a.answer_preference(distributions, shape)
    _metric_configs(builder, preference, "answer_preference", "joint")
    descriptive = quality[quality.status.eq("descriptive") & quality.metric.eq("ece")]
    overconfidence = group_a.overconfidence_by_dataset(reliability)
    calibration = pd.concat([descriptive[["provider", "dataset_id", "metric", "value"]],
                             overconfidence[["provider", "dataset_id", "metric", "value"]]], ignore_index=True)
    _metric_configs(builder, calibration, "calibration", "joint")
    scored = quality[quality.status.eq("descriptive")]
    if scored.duplicated(["provider", "dataset_id", "metric"]).any():
        raise ValueError("A1 quality has several values for one model, dataset and metric")
    _metric_configs(builder, scored, "quality", "joint")
    historical_hardware = _source_evidence("A1", receipt).get("feature_hardware")
    cost = {}
    for row in profile.to_dict("records"):
        per_1000 = _num(row.get("gpu_hours_per_1000_requests"))
        metrics = {k: _num(row.get(k)) for k in ("successful_gpu_hours", "distinct_requests", "gpu_hours_per_1000_requests",
                                                  "parameters_billion", "successful_datasets", "audited_datasets")}
        metrics["gpu_seconds_per_1000_requests"] = None if per_1000 is None else per_1000 * 3600.0
        builder.add("decision", row["provider"], store.ALL_DATASETS,
                    Configuration(arm="compute", predictor=None, feature_set=None, status="ok", metrics=metrics,
                                  per_fold=[], ci={}))
        cost[row["provider"]] = _panel_cost(row, historical_hardware=historical_hardware)
    records = builder.records(cost)

    # -- recompute every A1 headline number from the stored summaries ---------------------
    original = values.groupby(["provider", "metric"]).value.median().unstack("metric")
    rebuilt_values = pd.concat([_stored(records, "profile", "joint"), _stored(records, consensus, "joint")])
    rebuilt = rebuilt_values.groupby(["provider", "metric"]).value.median().unstack("metric")
    assert_equal("A1 profile medians per model (section 3)", _sort(original), _sort(rebuilt), checks)
    original = shift.groupby("provider").value.median()
    rebuilt = _stored(records, "mode_shift").groupby("provider").value.median()
    assert_equal("A1 median joint minus per-column entropy (section 4)", original.sort_index(), rebuilt.sort_index(), checks)
    original = preference.pivot_table(index=["metric", "dataset_id"], columns="provider", values="value").round(3)
    rebuilt = _stored(records, "answer_preference", "joint").pivot_table(index=["metric", "dataset_id"],
                                                                         columns="provider", values="value").round(3)
    assert_equal("A1 answer preference per dataset and model (section 4)", _sort(original), _sort(rebuilt), checks)
    assert_equal("A1 every stand-alone score (section 5)",
                 scored.pivot_table(index=["dataset_id", "metric"], columns="provider", values="value").round(4),
                 _stored(records, "quality", "joint").pivot_table(index=["dataset_id", "metric"], columns="provider",
                                                                  values="value").round(4), checks)
    gap = overconfidence.pivot_table(index="dataset_id", columns="provider", values="value").round(4)
    calib = _stored(records, "calibration", "joint")
    rebuilt_gap = calib[calib.metric.eq("overconfidence")].pivot_table(index="dataset_id", columns="provider",
                                                                       values="value").round(4)
    assert_equal("A1 mean confidence minus accuracy (section 5)", _sort(gap), _sort(rebuilt_gap), checks)
    stored_profile = pd.DataFrame([{"provider": r.component.name, **c.metrics} for r in records
                                   for c in r.configurations if c.arm == "compute"]).set_index("provider")
    assert_equal("A1 GPU-hours per 1,000 requests (section 2)",
                 profile.set_index("provider").gpu_hours_per_1000_requests.sort_index().astype(float),
                 stored_profile.gpu_hours_per_1000_requests.sort_index().astype(float), checks)
    missing = sorted(set(roster) - {r.component.name for r in records})
    checks.append({"check": "A1 cohort members with records", "equal": not missing, "missing": missing})
    return _attach_a1_response_bias(records, receipt, checks)


def _attach_a1_response_bias(records, comparison, checks):
    """Append verified native response-bias summaries to their model/dataset A1 records.

    Joint requests and the joint-versus-column coherence have one row per model and dataset;
    per-column measurements give each available text field equal weight within a dataset.
    """
    from decisionlift.core.provenance import config_version
    from decisionlift.evaluations.A import response_bias
    from decisionlift.evaluations.common.study_export import AWAITING

    frames, receipt = response_bias.read_export(cohort=comparison["decision_cohort"])
    if receipt["status"] == AWAITING:
        return records
    section = response_bias.SECTION
    run_versions = (receipt.get("run") or {}).get("versions", {})
    site, _, job = str(receipt.get("origin", "")).partition(":")
    # Native: measured by a job at the same site (`core.platform.job_origin`) as the A1 comparison.
    native_site = str(comparison.get("origin", "")).partition(":")[0]
    if (receipt["status"] != "verified_export" or receipt.get("comparison_sha256") != comparison["sha256"]
            or not site or site != native_site or not job
            or run_versions.get(section) != config_version(section) or run_versions.get("A1") != config_version("A1")):
        raise ValueError("A1 response-bias measurements lack matching native, comparison and section provenance")

    additions, covered = defaultdict(list), set()
    for table in response_bias.TABLES:
        frame = frames[table]
        name = f"response_bias/{table}"
        covered |= set(zip(frame.provider, frame.dataset_id))
        if table == "inventory" or frame.empty:
            continue
        measures = [c for c in frame if _is_numeric(frame[c])]
        whole = frame[frame.representation.ne("per_column")]
        if whole.duplicated(["provider", "dataset_id", "representation"]).any():
            raise ValueError(f"A1 {name} has several rows for one model, dataset and request mode")
        for row in whole.to_dict("records"):
            additions[(row["provider"], row["dataset_id"])].append(Configuration(
                arm=name, predictor=None, feature_set=row["representation"], status="ok",
                metrics={m: _num(row[m]) for m in measures}))
        columns = frame[frame.representation.eq("per_column")]
        means = [m for m in measures if m not in {"rows", "unique_inputs"}]
        for key, fields in columns.groupby(["provider", "dataset_id"], sort=False):
            averaged = {metric: _num(value) for metric, value in fields[means].mean().items()}
            additions[key].append(Configuration(arm=name, predictor=None, feature_set="per_column",
                                                status="ok", metrics={**averaged, "text_groups": len(fields)}))
    expected = {(r.component.name, r.dataset.name) for r in records if r.dataset.name != store.ALL_DATASETS}
    if covered != expected:
        raise ValueError("A1 response-bias measurements do not cover the original model and dataset panel")

    result = []
    artifact = _evidence(receipt["sha256"], receipt.get("path"))
    for record in records:
        extra = additions.get((record.component.name, record.dataset.name))
        if extra:
            old = record.provenance
            run = receipt.get("run") or {}
            provenance = replace(old, versions={**old.versions, f"run:{section}": run_versions[section],
                                                f"{section}:export_schema": canonical_schema(receipt["schema"]),
                                                **({f"{section}:commit": run["commit"]} if run.get("commit") else {})},
                                 job_ids=list(dict.fromkeys([*old.job_ids, job])),
                                 artifact_checksums={**old.artifact_checksums, **artifact})
            record = replace(record, configurations=(*record.configurations, *extra), provenance=provenance)
        result.append(record)
    for table in ("calibration", "length_sensitivity"):
        frame = frames[table]
        if frame.empty:
            continue
        measures = [c for c in frame if _is_numeric(frame[c]) and c not in {"rows", "unique_inputs"}]
        original = (frame[frame.representation.eq("per_column")].groupby(["provider", "dataset_id"])[measures]
                    .mean().round(10).sort_index())
        stored = _stored(result, f"response_bias/{table}", "per_column")
        rebuilt = (stored[stored.metric.isin(measures)].pivot_table(index=["provider", "dataset_id"], columns="metric",
                                                                    values="value", dropna=False)
                   .reindex(columns=measures).round(10).sort_index())
        rebuilt.columns.name = None
        assert_equal(f"A1 response bias {table}: equal-field means per dataset", original, rebuilt, checks)
    return result


def convert_a2(suite, checks: list) -> list[ScoreRecord]:
    from decisionlift.evaluations.A import group_a, study_reports
    from decisionlift.evaluations.common.cohorts import cohort_record

    cohort = getattr(suite, "campaign_cohort", None)
    roster = cohort_record(cohort)["decision_roster"]
    frames, receipt = study_reports.robustness_export_tables(cohort=cohort)
    if not str(receipt.get("status", "")).startswith("verified"):
        raise SystemExit(f"A2 export is not verified: {receipt.get('status')}")
    frames = group_a.cohort_frames(frames, roster)
    builder = Builder(suite.name, "A2", receipt)
    excess = group_a.excess_by_dataset(frames["mode_effects"])
    for row in excess.to_dict("records"):
        builder.add("decision", row["provider"], row["dataset"], Configuration(
            arm=f"stability/{row['factor']}", predictor=None, feature_set=row["mode"], status="ok",
            metrics={k: _num(row[k]) for k in ("mean_tv", "excess_tv", "flip_rate", "min_matched_requests_per_variant",
                                               "max_matched_requests_per_variant", "matched_presentations")},
            per_fold=[], ci={}))
    skill = group_a.averaging_skill_by_dataset(frames["averaging_quality"])
    for row in skill.to_dict("records"):
        builder.add("decision", row["provider"], row["dataset"], Configuration(
            arm=f"averaging_skill/{row['factor']}", predictor=None, feature_set=row["contrast"], status="ok",
            metrics={"skill": _num(row["skill"])}, per_fold=[], ci={}))
    builder.add_rows("decision", frames["wording_averaging"], "wording_averaging", lambda r: r["mode"],
                     dataset="dataset")
    builder.add_rows("decision", frames["sources"], "source", dataset="dataset")
    records = builder.records()

    effects = frames["mode_effects"]
    stored = pd.DataFrame([{"dataset": r.dataset.name, "provider": r.component.name, "mode": c.feature_set,
                            "factor": c.arm.split("/", 1)[1], **c.metrics}
                           for r in records for c in r.configurations if c.arm.startswith("stability/")])
    key = ["dataset", "provider", "mode", "factor"]
    assert_equal("A2 stored stability configurations = excess_by_dataset",
                 excess.sort_values(key).reset_index(drop=True)[stored.columns.tolist()],
                 stored.sort_values(key).reset_index(drop=True), checks)
    ordered = stored.sort_values(key).reset_index(drop=True)
    assert_equal("A2 excess change over replay with dataset-bootstrap CI (section 2)",
                 group_a.summarize(excess.sort_values(key).reset_index(drop=True), ["provider", "mode", "factor"],
                                   "excess_tv"),
                 group_a.summarize(ordered, ["provider", "mode", "factor"], "excess_tv"), checks)
    del effects
    stored_skill = pd.DataFrame([{"dataset": r.dataset.name, "provider": r.component.name, "contrast": c.feature_set,
                                  "factor": c.arm.split("/", 1)[1], "skill": c.metrics["skill"]}
                                 for r in records for c in r.configurations if c.arm.startswith("averaging_skill/")])
    columns = ["dataset", "provider", "factor", "contrast"]
    assert_equal("A2 stored averaging skill = averaging_skill_by_dataset (section 3)",
                 skill[[*columns, "skill"]].sort_values(columns).reset_index(drop=True).astype({"skill": float})
                 .rename_axis(None, axis=1),
                 stored_skill[[*columns, "skill"]].sort_values(columns).reset_index(drop=True).astype({"skill": float}),
                 checks)
    return _attach_meaning_receipts(records, roster, suite.datasets, cohort=cohort)


def _attach_meaning_receipts(records, roster, datasets, *, cohort="open_weight"):
    import json

    from decisionlift.evaluations.A import meaning_swap

    tables, exported = meaning_swap.read_export(cohort=cohort)
    if exported["status"] == "awaiting_export":
        return records
    if exported["status"] != "verified_export":
        raise ValueError(f"Unverified scientific meaning-swap export: {exported['status']}")
    path = Path(exported["path"])
    paired = {(row.provider, row.dataset): row for row in tables["sources"].itertuples(index=False)
              if row.provider in roster and row.dataset in datasets}
    result = []
    for record in records:
        row = paired.pop((record.component.name, record.dataset.name), None)
        if row is not None:
            if (record.component.kind != "decision" or record.component.revision != row.model_revision
                    or record.dataset.revision != row.dataset_revision):
                raise ValueError("Meaning-swap source does not match the scored model and dataset revision")
            body = json.loads(row.receipt_json)
            source = path.parent / row.dataset / row.provider / digest(body["design"])
            store_path = source.with_suffix(".sqlite3")
            metrics, ci = meaning_swap.record_metrics(body["summary"], store_path, row.store_sha256,
                                                      body.get("question_kind"), **INTERVAL)
            configuration = Configuration(arm="meaning_swap", predictor=None, feature_set="all_requests",
                                          status="ok", metrics=metrics, ci=ci)
            versions = {**record.provenance.versions, **{f"run:{k}": v for k, v in body["run"]["versions"].items()},
                        "meaning_swap_export_schema": exported["schema"], "meaning_swap_commit": body["run"]["commit"]}
            jobs = dict.fromkeys([*record.provenance.job_ids, *body["native_jobs"], exported["origin"].split(":")[-1]])
            provenance = replace(record.provenance, versions=versions, created=exported["created_utc"], job_ids=list(jobs),
                                 artifact_checksums={**record.provenance.artifact_checksums,
                                                     **_evidence(exported["sha256"], path),
                                                     **_evidence(row.receipt_sha256, source.with_suffix(".json")),
                                                     **_evidence(row.store_sha256, store_path)})
            record = replace(record, configurations=(*record.configurations, configuration), provenance=provenance)
        result.append(record)
    if paired:
        raise ValueError(f"Meaning-reversal receipts without the corresponding qualified A2 result: {sorted(paired)}")
    return result


def convert_a3(suite, checks: list) -> list[ScoreRecord]:
    from decisionlift.evaluations.A import group_a, study_reports
    from decisionlift.evaluations.common.cohorts import cohort_record

    cohort = getattr(suite, "campaign_cohort", None)
    roster = cohort_record(cohort)["decision_roster"]
    frames, receipt = study_reports.geometry_export_tables(cohort=cohort)
    if not str(receipt.get("status", "")).startswith("verified"):
        raise SystemExit(f"A3 export is not verified: {receipt.get('status')}")
    frames = group_a.cohort_frames(frames, roster)
    builder = Builder(suite.name, "A3", receipt)
    comparisons, references = frames["comparisons"], frames["encoder_references"]
    metrics = ("spearman", "null_mean", "neighbour_overlap", "chance_overlap", "fields", "undefined_fields")
    by_dataset = group_a.geometry_by_dataset(comparisons)
    for row in by_dataset.to_dict("records"):
        builder.add("decision", row["provider"], row["dataset"], Configuration(
            arm=f"geometry/{row['encoder']}", predictor=None, feature_set=None, status="ok",
            metrics={k: _num(row[k]) for k in metrics}, per_fold=[], ci={}))
    # Encoder-encoder references live in the left encoder's record, fields averaged equally.
    as_pairs = references.rename(columns={"left_encoder": "provider", "right_encoder": "encoder"})
    reference_by_dataset = group_a.geometry_by_dataset(as_pairs)
    for row in reference_by_dataset.to_dict("records"):
        builder.add("embedder", row["provider"], row["dataset"], Configuration(
            arm=f"geometry/{row['encoder']}", predictor=None, feature_set=None, status="ok",
            metrics={k: _num(row[k]) for k in metrics}))
    records = builder.records()

    def stored(kind):
        return pd.DataFrame([{"dataset": r.dataset.name, "provider": r.component.name,
                              "encoder": c.arm.split("/", 1)[1], **c.metrics}
                             for r in records if r.component.kind == kind for c in r.configurations])

    keys = ["dataset", "provider", "encoder"]
    rebuilt = stored("decision")
    columns = [*keys, *metrics]
    expected = by_dataset[columns].sort_values(keys).reset_index(drop=True)
    assert_equal("A3 stored geometry = geometry_by_dataset", expected,
                 rebuilt[columns].sort_values(keys).reset_index(drop=True), checks)
    for metric, section in (("spearman", "2"), ("neighbour_overlap", "3")):
        assert_equal(f"A3 {metric} per model and encoder with dataset-bootstrap CI (section {section})",
                     group_a.summarize(expected, ["provider", "encoder"], metric),
                     group_a.summarize(rebuilt[columns].sort_values(keys).reset_index(drop=True),
                                       ["provider", "encoder"], metric), checks)
    expected = reference_by_dataset[columns].sort_values(keys).reset_index(drop=True)
    assert_equal("A3 stored encoder references = equal-field means per dataset", expected,
                 stored("embedder")[columns].sort_values(keys).reset_index(drop=True), checks)
    original = group_a.encoder_reference_summary(references).set_index(["left_encoder", "right_encoder"])["mean"]
    rebuilt_references = expected.dropna(subset=["spearman"]).groupby(["provider", "encoder"]).spearman.mean()
    assert_equal("A3 encoder-encoder reference (section 2)", original.round(12).to_numpy().tolist(),
                 rebuilt_references.round(12).to_numpy().tolist(), checks)
    per_dataset = by_dataset.pivot_table(index="dataset", columns="encoder", values="spearman", aggfunc="median").round(3)
    assert_equal("A3 median distance correlation within each dataset (section 2)", per_dataset,
                 rebuilt.pivot_table(index="dataset", columns="encoder", values="spearman", aggfunc="median").round(3),
                 checks)
    return records


def checked_export(converter):
    """Adapt a Group A export reader to the standard evaluation scoring hook."""
    def score(suite):
        checks = []
        paths = {}
        score.evidence.clear()
        token = _EVIDENCE.set(paths)
        try:
            records = converter(suite, checks)
            failed = [check["check"] for check in checks if not check["equal"]]
            if not checks or failed:
                raise ValueError(f"Scientific export failed its score comparisons: {failed}")
        finally:
            _EVIDENCE.reset(token)
        score.evidence.update(paths)
        return records

    # Local files behind the evidence keys of the records built (`{sha256: path}`), so the
    # migration can install them in the suite bundle.
    score.evidence = {}
    return score
