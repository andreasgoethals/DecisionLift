"""Layer 3 of the results: summary tables rebuilt from sealed records and suite attestations.

`collect(suite)` reads every current record of a suite (a loaded `decisionlift.suites.Suite`) and writes, as Parquet and CSV, into
`results/<suite>/summaries/`:

    records          one row per score record (identity, versions, checksum)
    per_dataset      every per-dataset metric of every configuration (source-row copies excluded)
    leaderboard      primary utility with its interval, robustness and secondary views, the
                     behaviour profile and the cost axis, one row per decision model
    predictor_matrix mean gain of every decision model with every predictor (weak ones included)
    rank_agreement   Kendall tau-b of the model ranking between predictor pairs
    behaviour        meaning-following (validity), stability and calibration per decision model
    cost             measured GPU-seconds per 1,000 requests with the recorded hardware, tokens
    models           every component of the suite with its registry identity and gate status
    site_per_dataset the compact per-dataset view of the results page
    paired_gains     every headroom-normalised gain per model, predictor and dataset
    metric_intervals every per-dataset interval stored in a record (estimand, unit, seed)
    model_differences paired model-versus-model differences (utility, behaviour axes) with
                     dataset bootstrap intervals that share one seed across pairs

`sources.json` lists the checksum of every record read and the headline context (status,
strong predictors and how they were chosen); `MANIFEST.json` checksums every table. There is no
composite score: utility, behaviour and cost stay separate axes.

Configurations whose `per_fold` entries carry a `source` key are lossless copies of the rows of
an export, written by records before the native Group A format (which keeps the export itself
as checksummed evidence instead); summaries read only the per-dataset configurations.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.results import artifacts, headline, store
from decisionlift.results.scoring import HEADLINE_METRICS

TABLES = ("records", "per_dataset", "leaderboard", "predictor_matrix", "rank_agreement", "behaviour",
          "cost", "models", "site_per_dataset", "paired_gains", "metric_intervals", "model_differences")


def is_source_copy(configuration) -> bool:
    return configuration.source is not None or any(isinstance(f, dict) and "source" in f for f in configuration.per_fold)


def _task_types() -> dict:
    from decisionlift.core import registry

    return {name: d.meta.task_type for name, d in registry.datasets().items()}


def record_table(items, *, hashes=None) -> pd.DataFrame:
    rows = []
    for path, record in items:
        rows.append({"evaluation": record.evaluation, "evaluation_version": record.evaluation_version,
                     "kind": record.component.kind, "component": record.component.name,
                     "revision": record.component.revision, "dataset": record.dataset.name,
                     "dataset_revision": record.dataset.revision, "configurations": len(record.configurations),
                     "created": record.provenance.created,
                     "sha256": hashes[path] if hashes is not None else store.record_sha256(path)})
    return pd.DataFrame(rows, columns=["evaluation", "evaluation_version", "kind", "component", "revision", "dataset",
                                       "dataset_revision", "configurations", "created", "sha256"])


def per_dataset_table(records, task_types: dict) -> pd.DataFrame:
    rows = []
    for record in records:
        for c in record.configurations:
            if is_source_copy(c):
                continue
            for metric, value in c.metrics.items():
                rows.append({"evaluation": record.evaluation, "kind": record.component.kind,
                             "component": record.component.name, "dataset": record.dataset.name,
                             "task_type": task_types.get(record.dataset.name), "arm": c.arm,
                             "predictor": c.predictor, "variant": c.feature_set, "status": c.status,
                             "metric": metric, "value": np.nan if value is None else float(value)})
    columns = ["evaluation", "kind", "component", "dataset", "task_type", "arm", "predictor", "variant",
               "status", "metric", "value"]
    return pd.DataFrame(rows, columns=columns)


def interval_table(records) -> pd.DataFrame:
    """Preserve the measured interval, estimand and sampling unit, including archived A2 request counts."""
    columns = ["evaluation", "component", "dataset", "arm", "predictor", "variant", "metric",
               "estimate", "lower", "upper", "level", "method", "unit", "source_row"]
    rows = []
    for record in records:
        for config in record.configurations:
            if config.status != "ok":
                continue
            for metric, interval in config.ci.items():
                if not isinstance(interval, dict) or not {"lower", "upper"} <= interval.keys():
                    continue
                rows.append([record.evaluation, record.component.name, record.dataset.name, config.arm,
                             config.predictor, config.feature_set, metric, config.metrics.get(metric),
                             interval["lower"], interval["upper"], interval.get("level"), interval.get("method"),
                             interval.get("unit"), (config.source or {}).get("row")])
    return pd.DataFrame(rows, columns=columns)


def _axis_values(per_dataset: pd.DataFrame, axis: dict) -> pd.DataFrame:
    part = per_dataset[(per_dataset.evaluation == axis["evaluation"]) & (per_dataset.arm == axis["arm"])
                       & (per_dataset.metric == axis["metric"]) & (per_dataset.kind == "decision")
                       & (per_dataset.dataset != store.ALL_DATASETS)]
    # Collected records retain failed attempts for audit. Preselected metric frames may
    # omit the status column altogether.
    if "status" in part:
        part = part[part.status.eq("ok")]
    variant = axis.get("feature_set")
    part = part[part.variant.isna()] if variant is None else part[part.variant == variant]
    return part[["component", "dataset", "value"]]


def _axis_datasets(axis: dict, dataset_types: dict) -> set:
    """Use the declared task and input requirements, independent of observed coverage."""
    tasks = axis.get("task_types")
    excluded = set(axis.get("exclude_datasets", ()))
    return {d for d, task in dataset_types.items() if d not in excluded and (not tasks or task in tasks)}


def _panel_values(per_dataset: pd.DataFrame, axis: dict, dataset_types: dict | None) -> pd.DataFrame:
    values = _axis_values(per_dataset, axis)
    return values if dataset_types is None else values[values.dataset.isin(_axis_datasets(axis, dataset_types))]


def behaviour_table(per_dataset: pd.DataFrame, config: dict, components, *, dataset_types: dict) -> pd.DataFrame:
    """Rank a component only when its measurements cover the prespecified datasets for that axis."""
    interval = config.get("interval", {})
    rows = []
    for name, axis in (config.get("axes") or {}).items():
        expected = _axis_datasets(axis, dataset_types)
        values = _panel_values(per_dataset, axis, dataset_types)
        if values.duplicated(["component", "dataset"]).any():
            raise ValueError(f"Duplicate measurement for the {name} behaviour axis")
        for component in components:
            data = values[values.component == component].set_index("dataset").value
            data = data[np.isfinite(data)]
            complete = bool(expected) and set(data.index) == expected
            low, high = (headline.bootstrap_ci(data.to_numpy(), resamples=int(interval.get("resamples", 2000)),
                                               seed=int(interval.get("seed", 0)), level=float(interval.get("level", .95)))
                         if complete else (np.nan, np.nan))
            observed = data.mean() if len(data) else np.nan
            companion = axis.get("companion") or {}
            if companion:
                # A second reading of the same measurement (e.g. the unbounded meaning-following
                # ratio beside the bounded rate): its equal-dataset mean over the same datasets.
                other = _axis_values(per_dataset, {**axis, "metric": companion["metric"]})
                other = other[(other.component == component) & other.dataset.isin(data.index)]
                other = other[np.isfinite(other.value.astype(float))]
                paired = (len(data) and not other.dataset.duplicated().any()
                          and set(other.dataset) == set(data.index))
                companion_value = float(other.value.mean()) if paired else np.nan
            rows.append({"component": component, "axis": name, "label": axis.get("label", name),
                         "better": axis.get("better", "higher"), "value": observed if complete else np.nan,
                         "observed_value": observed, "ci_low": low, "ci_high": high, "datasets": len(data),
                         "expected_datasets": len(expected),
                         "status": "measured" if complete else "partial" if len(data) else "not_measured",
                         "source": f"{axis['evaluation']}/{axis['arm']}/{axis.get('feature_set') or '-'}/{axis['metric']}",
                         "companion_metric": companion.get("metric"), "companion_label": companion.get("label"),
                         "companion_value": companion_value if companion else np.nan})
    return pd.DataFrame(rows, columns=BEHAVIOUR_COLUMNS)


BEHAVIOUR_COLUMNS = ["component", "axis", "label", "better", "value", "observed_value", "ci_low", "ci_high",
                     "datasets", "expected_datasets", "status", "source", "companion_metric", "companion_label",
                     "companion_value"]


def model_differences(per_dataset: pd.DataFrame, gains: pd.DataFrame, strong: list[str], config: dict,
                      behaviour: pd.DataFrame, complete_utility, *, dataset_types: dict | None = None) -> pd.DataFrame:
    """Paired model-versus-model differences with percentile bootstrap intervals over datasets.

    For each measure (utility on the strong predictors, each behaviour axis) and each pair of
    components measured on the SAME complete dataset panel, the per-dataset difference
    `a - b` is resampled over datasets; every pair uses the same seed, so intervals of
    different pairs come from identical dataset draws. Only complete components take part.
    `dataset_types` (suite dataset -> task type) restricts each behaviour axis to the same panel
    as `behaviour_table`.
    """
    from decisionlift.results.metrics import bootstrap_interval

    columns = ["measure", "component_a", "component_b", "difference", "ci_low", "ci_high", "datasets",
               "better", "resamples", "seed"]
    panels = {}
    if not gains.empty and strong:
        matrix = gains[gains.predictor.isin(strong)].pivot(index=["component", "dataset"], columns="predictor",
                                                           values="gain")
        values = matrix.reindex(columns=strong).dropna().mean(axis=1).unstack("component")
        keep = [c for c in values.columns if c in set(complete_utility)]
        panels["utility"] = (values[keep], "higher", config.get("headline_interval", {}))
    for name, axis in (config.get("axes") or {}).items():
        measured = behaviour[(behaviour.axis == name) & (behaviour.status == "measured")].component
        values = _panel_values(per_dataset, axis, dataset_types)
        values = values[values.component.isin(set(measured))].pivot(index="dataset", columns="component",
                                                                     values="value")
        panels[name] = (values, axis.get("better", "higher"), config.get("interval", {}))
    rows = []
    for measure, (values, better, interval) in panels.items():
        resamples, seed = int(interval.get("resamples", 2000)), int(interval.get("seed", 0))
        names = sorted(values.columns)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                pair = values[[a, b]].dropna()
                diff = (pair[a] - pair[b]).to_numpy(float)
                low, high = bootstrap_interval(diff, resamples=resamples, seed=seed,
                                               level=float(interval.get("level", .95)))
                rows.append({"measure": measure, "component_a": a, "component_b": b,
                             "difference": float(diff.mean()) if len(diff) else np.nan, "ci_low": low,
                             "ci_high": high, "datasets": len(diff), "better": better,
                             "resamples": resamples, "seed": seed})
    return pd.DataFrame(rows, columns=columns)


def _reviewed_cost(record, evidence):
    """Allocation totals use distinct inputs. Timed inference has its own, often smaller, denominator."""
    success, lost = evidence["successful_gpu_seconds"], evidence["interrupted_gpu_seconds"]
    timed, inference = evidence["timed_requests"], evidence["inference_gpu_seconds"]
    total, n = success + lost, record.cost.requests
    if (evidence["component"] != record.component.name or not n or n != evidence["requests"]
            or not record.cost.gpu_seconds or not np.isclose(success, record.cost.gpu_seconds, rtol=1e-12)
            or not 0 < timed <= n or not 0 < inference <= total or lost < 0):
        raise ValueError("Allocation review does not match the recorded workload")
    return {"gpu_seconds": total, "gpu_seconds_per_1000_requests": total * 1000 / n,
            "successful_gpu_seconds": success, "interrupted_gpu_seconds": lost,
            "timed_requests": timed, "inference_gpu_seconds": inference}


def cost_table(records, config: dict) -> pd.DataFrame:
    rows = []
    reviews = config.get("allocation_review", {}).get("records", {})
    for record in records:
        if record.evaluation != config.get("evaluation") or record.dataset.name != store.ALL_DATASETS:
            continue
        # A failed run can still consume resources. Only publish rates for successful arms.
        candidates = [c for c in record.configurations if c.status == "ok" and c.arm == config.get("arm")
                      and all(getattr(c, k) == config[k] for k in ("predictor", "feature_set") if k in config)]
        if len(candidates) > 1:
            raise ValueError(f"Ambiguous cost arm for {record.component.name}. Specify the configuration in the suite.")
        compute = next(iter(candidates), None)
        metrics = compute.metrics if compute else {}
        row = {"component": record.component.name, "kind": record.component.kind,
               "gpu_seconds": record.cost.gpu_seconds, "requests": record.cost.requests,
               "tokens": record.cost.tokens, "hardware": record.cost.hardware,
               **{m: metrics[m] for m in config.get("metrics", ()) if m in metrics}}
        if compute and reviews and (evidence := reviews.get(gate_digest(record))):
            row.update(_reviewed_cost(record, evidence))
        rows.append(row)
    columns = ["component", "kind", "gpu_seconds", "requests", "tokens", "hardware", *config.get("metrics", ())]
    if any("timed_requests" in row for row in rows):
        columns.extend(("successful_gpu_seconds", "interrupted_gpu_seconds", "timed_requests", "inference_gpu_seconds"))
    return pd.DataFrame(rows, columns=list(dict.fromkeys(columns)))


def gate_digest(record) -> str:
    """Bind the suite owner's independent review to the entire submitted record."""
    import hashlib

    content = json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(content).hexdigest()


def _independently_reviewed(record, attestations) -> bool:
    review = attestations.get(gate_digest(record), {})
    return review.get("status") == "verified" and all(review.get(k) for k in ("method", "verifier", "date"))


def models_table(records, gates, *, attestations=None) -> pd.DataFrame:
    from decisionlift.core import registry

    seen = {}
    for record in records:
        seen.setdefault((record.component.kind, record.component.name), record.component.revision)
    gate_status = {}
    attestations = attestations or {}
    for record in records:
        if record.evaluation in gates:
            accepted = (record.dataset.name == store.ALL_DATASETS and bool(record.configurations)
                        and all(c.status == "ok" and c.metrics.get("accepted") == 1 for c in record.configurations))
            key = record.component.name, record.evaluation
            verified = accepted and _independently_reviewed(record, attestations)
            status = "accepted" if verified else "self_reported" if accepted else "not_accepted"
            if key in gate_status and gate_status[key] != status:
                status = "not_accepted"
            gate_status[key] = status
    rows = []
    for (kind, name), revision in sorted(seen.items()):
        try:
            plugin = registry.component(name)
        except ValueError:
            plugin = None
        row = {"kind": kind, "component": name, "revision": revision,
               "display_name": getattr(plugin, "display_name", None) or getattr(plugin, "model", None) or name,
               "model": getattr(plugin, "model", None), "provider": getattr(plugin, "provider", None),
               "family": getattr(plugin, "family", None), "access": getattr(plugin, "access", None),
               "training": getattr(plugin, "training", None)}
        for gate in gates:
            if getattr(registry.evaluation(gate), "gate_scope", "component") == "campaign":
                row[f"gate_{gate}"] = "campaign_gate"
                continue
            accepted = gate_status.get((name, gate))
            row[f"gate_{gate}"] = accepted or "no_record"
        rows.append(row)
    columns = ["kind", "component", "revision", "display_name", "model", "provider", "family", "access", "training",
               *(f"gate_{gate}" for gate in gates)]
    return pd.DataFrame(rows, columns=columns)


def qualification(gates: pd.Series) -> str:
    """One decision model's qualification from its component-gate statuses (worst first)."""
    statuses = set(gates.dropna())
    for status in ("not_accepted", "no_record", "self_reported"):
        if status in statuses:
            return status
    return "verified" if statuses == {"accepted"} else "no_record"


def site_per_dataset(per_dataset: pd.DataFrame, gains: pd.DataFrame, strong: list[str], behaviour_cfg: dict,
                     *, dataset_types: dict | None = None):
    """Compact per-dataset rows for the results page: the behaviour axes and the paired gain."""
    parts = []
    for name, axis in (behaviour_cfg.get("axes") or {}).items():
        parts.append(_panel_values(per_dataset, axis, dataset_types).assign(measure=name))
    if not gains.empty and strong:
        matrix = gains.pivot(index=["component", "dataset"], columns="predictor", values="gain")
        strong_gains = matrix.reindex(columns=strong).dropna().mean(axis=1)
        parts.append(strong_gains.rename("value").reset_index().assign(measure="utility"))
    columns = ["component", "dataset", "measure", "value"]
    parts = [p[columns] for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


def build(suite, root: Path | None = None) -> dict[str, pd.DataFrame | dict]:
    """Every summary table of one suite (a loaded `decisionlift.suites.Suite`), in memory."""
    suite_name = suite.name
    from decisionlift.results.schema import ScoreRecord
    from decisionlift.results.scoring import check_b5_record

    items, hashes = [], {}
    for path, data in store.iter_record_bytes(suite_name, root):
        record = ScoreRecord.from_dict(json.loads(data))
        if path != record.path(root or store.default_root()):
            raise ValueError(f"Result identity differs from its stored path: {path}")
        items.append((path, record))
        hashes[path] = hashlib.sha256(data).hexdigest()
    records = [r for _, r in items]
    if len({r.evaluation_version for r in records if r.evaluation == "B5"}) > 1:
        raise ValueError("Cannot collect a mixture of archived and revised B5 records")
    for record in records:
        if record.suite != suite_name:
            raise ValueError(f"A {record.suite} record is stored under suite {suite_name}")
    from decisionlift.core.registry import datasets
    from decisionlift.core.registry import evaluations as registry_evaluations
    catalogue = datasets()
    task_types = {name: d.meta.task_type for name, d in catalogue.items()}
    for record in records:
        check_b5_record(record, task_types.get(record.dataset.name))
    attributions = [{"id": name, "name": catalogue[name].meta.display_name, "source": catalogue[name].meta.source,
                     "revision": catalogue[name].meta.revision, "licence": catalogue[name].meta.licence,
                     "licence_source": getattr(catalogue[name].meta, "licence_source", None)}
                    for name in suite.datasets]
    per_dataset = per_dataset_table(records, task_types)
    config = {**suite.headline, "expected_datasets": list(suite.datasets)}
    scores = headline.headline_scores(records, task_types)
    decision_components = sorted({r.component.name for r in records if r.component.kind == "decision"})
    suite_types = {d: task_types.get(d) for d in suite.datasets}
    behaviour = behaviour_table(per_dataset, suite.behaviour, decision_components, dataset_types=suite_types)
    cost = cost_table(records, suite.cost)
    models = models_table(records, suite.gates, attestations=getattr(suite, "attestations", {}))
    component_gates = [f"gate_{gate}" for gate in suite.gates
                       if getattr(registry_evaluations()[gate], "gate_scope", "component") != "campaign"]
    if component_gates:
        qualified = models[models.kind.eq("decision")].set_index("component")[component_gates].eq("accepted").all(axis=1)
    if suite.headline:
        def panel_values(frame):
            frame = frame[frame.dataset.isin(suite.datasets)]
            strong, _ = headline.strong_predictors(frame, config)
            return headline.utility_panel(frame, headline.paired_gains(frame, config), strong, config).set_index("component")

        observed = panel_values(scores)
        reviews = getattr(suite, "attestations", {})
        relevant = {config["evaluation"], *(r["evaluation"] for r in (config.get("secondary") or {}).values())}
        checked = [r for r in records if r.evaluation in relevant and _independently_reviewed(r, reviews)]
        scores = headline.headline_scores(checked, task_types)
        reviewed = panel_values(scores).utility
        if component_gates:
            scores = scores[scores.kind.ne("decision") | scores.component.isin(qualified[qualified].index)]

    table, context = headline.leaderboard(scores, config)
    leaderboard = pd.DataFrame({"component": pd.Series(decision_components, dtype=object)}).merge(
        table, on="component", how="left")
    if component_gates:
        gate_rows = models[models.kind.eq("decision")].set_index("component")[component_gates]
        leaderboard["qualification"] = leaderboard.component.map(gate_rows.apply(qualification, axis=1))
    elif suite.headline:
        leaderboard["qualification"] = "not_required"
    if suite.headline:
        # Coverage always describes the full observed panel (reviewed or not); only the
        # ranked utility waits for review. A complete submission that passed its gates
        # shows its observed utility labelled `pending_review`, never as `partial`.
        for column in ("coverage_status", "datasets", "eligible_datasets", "observed_utility"):
            leaderboard[column] = (leaderboard.component.map(observed[column]) if column in observed
                                   else pd.Series(np.nan, index=leaderboard.index, dtype=object))
        complete = leaderboard.coverage_status.eq("complete")
        passing = leaderboard.qualification.isin(["verified", "self_reported", "not_required"])
        verified = leaderboard.component.map(reviewed).notna() & leaderboard.qualification.isin(["verified", "not_required"])
        leaderboard["score_review"] = np.select(
            [verified & complete, complete & passing, complete, leaderboard.coverage_status.eq("partial")],
            ["verified", "pending_review", "gate_not_passed", "partial"], "not_measured")
        ranked = leaderboard.score_review.eq("verified")
        leaderboard.loc[~ranked, ["utility", "ci_low", "ci_high"]] = np.nan
        leaderboard.loc[~ranked, "strong_predictors_used"] = ""
        leaderboard.loc[~leaderboard.score_review.isin(["verified", "pending_review"]), "observed_utility"] = np.nan
    axes = tuple((suite.behaviour.get("axes") or {}).keys())
    for axis in axes:
        values = behaviour[behaviour.axis == axis].set_index("component").value
        leaderboard[axis] = leaderboard.component.map(values)
    cost_metric = (suite.cost.get("metrics") or [None])[0]
    if cost_metric and not cost.empty:
        leaderboard[cost_metric] = leaderboard.component.map(cost.set_index("component")[cost_metric])
        leaderboard["hardware"] = leaderboard.component.map(cost.set_index("component").hardware)
    gains, relative = headline.relative_panel(
        context["gains"], leaderboard.loc[leaderboard.utility.notna(), "component"], context["strong_predictors"])
    leaderboard["relative_score"] = leaderboard.component.map(relative)
    leaderboard["status"] = context["status"]
    shown_axes = [column for column in ("utility", "observed_utility", *axes, cost_metric)
                  if column in leaderboard]
    partial = set(behaviour.loc[behaviour.status == "partial", "component"])
    leaderboard = leaderboard[leaderboard[shown_axes].notna().any(axis=1) | leaderboard.component.isin(partial)
                              | leaderboard.get('datasets', pd.Series(index=leaderboard.index, dtype=float)).gt(0)]
    leaderboard = leaderboard.sort_values(["utility", "component"], ascending=[False, True],
                                          na_position="last", kind="mergesort").reset_index(drop=True)
    sources = {"suite": suite_name, "suite_version": suite.version, "records": len(items), "datasets": attributions,
               "record_sha256": {str(p.relative_to(store.suite_root(suite_name, root)).as_posix()):
                                 hashes[p] for p, _ in items},
               "headline": {k: context[k] for k in ("status", "strong_predictors", "strong_predictor_rule",
                                                     "mean_kendall_tau")},
               "cost_metric": cost_metric, "metrics": HEADLINE_METRICS}
    from decisionlift.results.metrics import HEADROOM_RULE

    if "interrupted_gpu_seconds" in cost:
        review = suite.cost["allocation_review"]
        sources["allocation_review"] = {
            "sha256": suite.cost["allocation_review_sha256"], "ledger_sha256": review["ledger_sha256"],
            "timing_sha256": review["timing_sha256"],
            "scope": "Cost and leaderboard include interrupted allocations. Per-dataset metrics retain original arms.",
        }
    sources["headroom_rule"] = HEADROOM_RULE
    budget = next((r.evaluation_version for r in records if r.evaluation == "B5"), None)
    if budget is not None and suite.label_budget:
        sources["label_budget"] = suite.budget_plan(budget)
    observations = site_per_dataset(per_dataset, context["gains"], context["strong_predictors"],
                                    suite.behaviour, dataset_types=suite_types)
    if suite.behaviour.get("reporting"):
        from decisionlift.results.answer_profile import profile

        sources["answer_reporting"] = {**suite.behaviour["reporting"], "axes": suite.behaviour["axes"]}
        leaderboard, observations = profile(leaderboard, observations, per_dataset, models, suite.behaviour, suite_types)
    # Existing releases use the default 95% for both panels. Preserve their manifests.
    levels = {label: float(section.get("interval", {}).get("level", .95))
              for label, section in (("utility", suite.headline), ("behaviour", suite.behaviour))}
    if any(level != .95 for level in levels.values()):
        sources["confidence_levels"] = levels
    return {"records": record_table(items, hashes=hashes), "per_dataset": per_dataset, "leaderboard": leaderboard,
            "paired_gains": gains, "metric_intervals": interval_table(records),
            "predictor_matrix": context["matrix"], "rank_agreement": context["rank_agreement"],
            "behaviour": behaviour, "cost": cost, "models": models,
            "model_differences": model_differences(
                per_dataset, context["gains"], context["strong_predictors"],
                {**suite.behaviour, "headline_interval": suite.headline.get("interval", {})}, behaviour,
                leaderboard.loc[leaderboard.utility.notna(), "component"], dataset_types=suite_types),
            "site_per_dataset": observations,
            "_sources": sources}


def check_inventory(table, sources):
    """The record table must identify the exact same cells and hashes as the manifest."""
    columns = ["evaluation", "component", "dataset", "sha256"]
    if not set(columns) <= set(table):
        raise ValueError("Missing summary record identities")
    budget = sources.get("label_budget", {})
    if not isinstance(budget, dict):
        raise ValueError("Invalid B5 label budget")
    version = budget.get("version")
    # A selective mirror can carry the suite budget without any B5 score records.
    b5 = table.evaluation.eq("B5")
    recorded = (set(table.loc[b5, "evaluation_version"])
                if "evaluation_version" in table else set())
    if version is None and sources.get("suite") == "decisionlift-v1" and not recorded <= {1}:
        raise ValueError("Missing B5 label budget for a revised release")
    if version is not None and (type(version) is not int or version not in (1, 2, 3)
                                or (b5.any() and recorded != {version})):
        raise ValueError("B5 label budget version differs from the score inventory")
    rows = {f"{e}/{c}/{d}.json": h for e, c, d, h in table[columns].itertuples(index=False, name=None)}
    if (len(rows) != len(table) or len(table) != sources.get("records")
            or rows != sources.get("record_sha256")):
        raise ValueError("Summary record rows differ from the source inventory")


def publish_tables(stage, folder):
    """Replace the manifest last. Restore the entire previous set on an interrupted replacement."""
    import shutil

    from decisionlift.core.utils.files import ReplacementBlocked, atomic_replace

    files = sorted(stage.iterdir(), key=lambda p: (p.name == artifacts.MANIFEST, p.name))
    backup = stage / "previous"
    backup.mkdir()
    updated = []
    try:
        for path in files:
            dest = folder / path.name
            if dest.exists():
                shutil.copyfile(dest, backup / path.name)
            atomic_replace(path, dest)
            updated.append(dest)
    except BaseException:
        errors = []
        for dest in reversed(updated):
            try:
                previous = backup / dest.name
                if previous.is_file():
                    atomic_replace(previous, dest)
                else:
                    dest.unlink(missing_ok=True)
            except OSError as exc:
                errors.append(exc)
        if errors:
            raise ReplacementBlocked(f"Cannot restore all previous tables. Recovery files retained at {stage}") from errors[0]
        raise


def collect(suite, root: Path | None = None) -> Path:
    """Rebuild `results/<suite>/summaries/` from the score records; returns the folder."""
    from decisionlift.core.utils.files import staging_directory
    from decisionlift.core.utils.locking import file_lock

    folder = store.summaries_dir(suite.name, root)
    folder.mkdir(parents=True, exist_ok=True)
    with file_lock(folder.parents[1] / ".locks" / "summaries" / (suite.name + ".lock")):
        built = build(suite, root)
        with staging_directory(folder.parents[1]) as stage:
            for name in TABLES:
                table = built[name]
                table.to_csv(stage / f"{name}.csv", index=False, lineterminator="\n")
                table.to_parquet(stage / f"{name}.parquet", index=False)
            (stage / "sources.json").write_text(json.dumps(built["_sources"], indent=1, sort_keys=True) + "\n",
                                                encoding="utf-8", newline="\n")
            artifacts.write_manifest(stage)
            if stale_records(suite.name, root, built["_sources"], records_required=True):
                raise ValueError("Score records changed during collection. Rebuild the summaries.")
            publish_tables(stage, folder)
    return folder


def load(suite_name: str, root: Path | None = None) -> dict[str, pd.DataFrame]:
    """The written summary tables (Parquet), for reports that never read records or artifacts."""
    folder = store.summaries_dir(suite_name, root)
    missing = [n for n in TABLES if not (folder / f"{n}.parquet").is_file()]
    if missing:
        raise FileNotFoundError(f"Summaries missing in {folder}: {missing}; run `decisionlift collect`")
    revision = artifacts.sha256_file(folder / artifacts.MANIFEST) if (folder / artifacts.MANIFEST).is_file() else None
    problems = artifacts.verify_manifest(folder)
    if problems:
        raise ValueError(f"Summary files differ from their release manifest: {problems[:3]}")
    out = {name: pd.read_parquet(folder / f"{name}.parquet") for name in TABLES}
    out["_sources"] = json.loads((folder / "sources.json").read_text(encoding="utf-8"))
    check_inventory(out["records"], out["_sources"])
    if revision != artifacts.sha256_file(folder / artifacts.MANIFEST) or artifacts.verify_manifest(folder):
        raise ValueError("Summary release changed during read. Retry after collection finishes.")
    out["_stale"] = stale_records(suite_name, root, out["_sources"])
    if out["_stale"]:
        warnings.warn(f"{len(out['_stale'])} score records changed since the summaries were collected "
                      f"({out['_stale'][:3]}); run `decisionlift collect`", UserWarning, stacklevel=2)
    return out


def stale_records(suite_name: str, root: Path | None, sources: dict, *, records_required=False) -> list[str]:
    """Score records added, changed or removed since `collect` (empty when none are present,
    as in a bundle that ships only its summaries)."""
    base = store.suite_root(suite_name, root)
    current = {p.relative_to(base).as_posix(): hashlib.sha256(data).hexdigest()
               for p, data in store.iter_record_bytes(suite_name, root)}
    if not current and not records_required:
        return []
    collected = sources.get("record_sha256") or {}
    changes = [f"added {name}" for name in current if name not in collected]
    changes += [f"changed {name}" for name in current
                if name in collected and current[name] != collected[name]]
    changes += [f"removed {name}" for name in collected if name not in current]
    return sorted(changes)
