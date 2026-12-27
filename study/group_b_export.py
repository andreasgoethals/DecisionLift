"""Group B: one compact, checksummed ZIP per experiment (B1-B6), built with a CPU job.

Follows the Group A pattern (`study_export`): fold records, predictions and row-level data stay
in the private result store; `python -m study.group_b_export --study B1` (Slurm:
`scripts/slurm/B_export.slurm B1`) writes one ZIP of Parquet tables plus
`manifest.json` (member SHA-256 values and a receipt; refused above 150 MB). The owner copies
only that ZIP to the same relative path under the local `output/`; each notebook reads
nothing else and shows an explicit waiting state when it is absent.

| Study | Folder and notebook | Phases read |
|---|---|---|
| B1 decision features | B/B1 | B1 |
| B2 frozen embeddings and decision + embedding | B/B2 | B1, B2 |
| B3 TAR and the label-trained classifier | B/B3 | B1, B3 |
| B6 when decision features help | B/B6 | B1, B2, B3, B6 (+ Group A exports, row cohorts) |
| B5 amount of labelled data | B/B5 | B5 |
| B4 native-text systems | B/B4 | B1, B4 |
"""

from __future__ import annotations

import argparse
import json
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.api import digest, file_sha256, load_yaml, paths, run_identity, versions
from decisionlift.evaluations.common import gains as group_b
from decisionlift.evaluations.common import study_export
from decisionlift.evaluations.common.cohorts import (  # noqa: F401  (re-exported for callers)
    RECIPE_COLUMNS,
    arm_recipe_id,
    cohort_key,
    cohort_name,
    cohort_recipes,
    cohort_record,
    comparison_plan,
    decision_roster,
    eligible_arms,
    pairing_identity,
    recipe_fields,
)
from decisionlift.evaluations.common.endpoints import HEADLINES
from decisionlift.results.metrics import HEADROOM_RULE, headroom_share

SCHEMA = "jevpfn.group_b.export.v1"
#: One export per experiment; each also carries the B1 arms it is compared with.
from decisionlift.evaluations.B.exports import REPRESENTATION_STUDIES, STUDIES  # noqa: E402,F401

COMMON_TABLES = ("coverage", "folds", "dataset_gains", "summary")
EXTRA_TABLES = {
    "B1": ("median_gains", "median_summary", "median_roster_gaps"),
    "B2": ("median_gains", "median_roster_gaps", "contrasts", "complementarity_pairs",
           "complementarity_summary"),
    "B3": ("median_gains", "median_roster_gaps", "contrasts", "complementarity_pairs",
           "complementarity_summary"),
    "B6": ("properties", "redundancy", "contrast_gains", "associations", "model_diagnostics",
           "model_dataset_diagnostics", "model_usefulness", "model_relations",
           "dataset_model_associations", "column_importance", "row_cohorts", "lodo_predictions",
           "lodo", "lodo_contrast_predictions", "lodo_contrasts", "lodo_per_model_predictions",
           "lodo_per_model"),
    "B5": ("size_gains", "pooled_raw", "pooled_share", "slopes", "dropped_sizes"),
    "B4": (),
}
#: B5's grid is large: only the headline and one proper score travel; all metrics stay on PROJECT.
B5_METRICS = ("roc_auc", "roc_auc_ovr_macro", "r2", "log_loss", "rmse")


def tables_for(study):
    return COMMON_TABLES + EXTRA_TABLES[study]


def export_path(study, cohort=None) -> Path:
    spec = STUDIES[study]
    file = Path(spec["file"])
    return paths.results_dir("group_b", f"{file.stem}.{cohort_key(cohort)}{file.suffix}", phase=spec["phase"])


def scientific_configs(names, *, roster=None):
    from decisionlift.evaluations.common.acceptance import EXECUTION_FIELDS

    configs = {}
    for name in names:
        cfg = {k: v for k, v in load_yaml(name).items() if k not in EXECUTION_FIELDS}
        if roster is not None:
            cfg.pop("initial_decision_providers", None)
            cfg.pop("decision_extensions", None)
            if "candidate_extractors" in cfg:
                cfg["candidate_extractors"] = [p for p in cfg["candidate_extractors"] if p in roster]
            if "feature_selectors" in cfg:
                cfg["feature_selectors"] = {p: v for p, v in cfg["feature_selectors"].items() if p in roster}
            if "dataset_feature_artifacts" in cfg:
                pins = {d: {p: v for p, v in providers.items() if p in roster}
                        for d, providers in cfg["dataset_feature_artifacts"].items()}
                cfg["dataset_feature_artifacts"] = {d: v for d, v in pins.items() if v}
        configs[name] = cfg
    return configs


def analysis_identity(study, cohort=None, *, b5_version=None) -> str:
    configs = scientific_configs(("B1", "B1/protocol", "B2",
                                  "B3", "B4", "B6",
                                  "B6/text_column_refits", "B5"),
                                 roster=decision_roster(cohort))
    if study != "B6":
        # Forecasts are derived from B6 alone. They never define a B1–B5 measurement.
        configs["B6"].pop("predict_in_advance", None)
    analysis = versions(*study_version_names(study))
    if b5_version is not None and b5_version != versions("B5")["B5"]:
        # All six archive identities include B5, even when B5 supplied no measurements.
        # Reconstruct that precise input, keeping every other configuration and version checked.
        from decisionlift.evaluations.common.data_efficiency import legacy_config

        configs["B5"] = legacy_config(configs["B5"], version=b5_version)
        if study == "B5":
            analysis["B5"] = b5_version
    return digest({"schema": SCHEMA, "study": study, "configs": configs, "cohort": cohort_record(cohort),
                   "analysis": analysis})


def study_version_names(study) -> tuple[str, ...]:
    """The configs whose declared versions identify a Group B export (B6 also reads A1/A2)."""
    return (study, *(("A1", "A2", "A2/meaning_swap") if study == "B6" else ()))


def _fold_metrics(batch):
    from decisionlift.evaluations.common.predictions import verified_folds
    from decisionlift.evaluations.common.records import fold_contents

    phase, recipes, metrics, *_ = batch
    rows = []
    for recipe in recipes:
        if type(recipe["outer_fold"]) is not int or recipe["outer_fold"] not in range(5):
            raise ValueError("Stored outer fold is outside the registered five-fold protocol")
    for recipe, records in verified_folds(recipes, phase):
        if records is None:
            records = fold_contents(recipe, phase)  # legacy file-backed folds
            if records is None:
                continue
        for _, record, _ in records:
            if record["metadata"]["prediction_role"] != "outer_test":
                continue
            base = {"phase": phase, **recipe_fields(recipe), "recipe_id": arm_recipe_id(recipe),
                    "data_identity": recipe.get("data_identity"),
                    "n_train": record["metadata"].get("n_train"),
                    "commit": (record.get("run") or {}).get("commit"),
                    "pairing_identity": pairing_identity(recipe)}
            values = dict(record["scores"]["metrics"])
            values["columns.representation"] = record["metadata"].get("representation_feature_count")
            values["seconds.fit"] = record["timing"]["stages"].get("fit", {}).get("wall_seconds")
            for name, value in values.items():
                if metrics is not None and name not in metrics:
                    continue
                if value is None or isinstance(value, (int, float)):
                    rows.append({**base, "metric": name, "value": value})
    return rows


def _bounded_fold_rows(batches, workers):
    """Consume in submission order without queuing a whole campaign in memory."""
    if workers == 1:
        for batch in batches:
            yield from _fold_metrics(batch)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for batch in batches:
            pending.append(pool.submit(_fold_metrics, batch))
            if len(pending) == workers:
                yield from pending.popleft().result()
        while pending:
            yield from pending.popleft().result()


def collect_folds(phases, *, metrics=None, cohort=None, providers=None, workers=1,
                  with_commits=False) -> pd.DataFrame:
    """Long table of complete outer-test fold metrics (scalar metrics; cohort scores excluded).

    An arm is complete only when ONE full recipe (``recipe_id``: every recipe field except the
    fold, including feature-artifact identities) has all five folds; folds of different recipes
    never combine, and two complete recipes of one arm are refused as ambiguous. A named
    cohort checks producer identities before reading scores. Historical unscoped callers
    can still inspect records written before producer selectors were captured.
    `with_commits` adds each record's recorded git commit (export provenance only).
    """
    from decisionlift.evaluations.common.predictions import iter_unique_recipes

    scope = None
    if cohort is not None or providers is not None:
        main = load_yaml("B1")
    if providers is not None:
        from decisionlift.evaluations.common.design import decision_versions

        if cohort is not None:
            raise ValueError("Select a named cohort or an explicit provider list")
        scope = {"decision_model_versions": decision_versions(providers)}
    elif cohort is not None:
        scope = cohort_record(cohort, main=main)
    def batches():
        for phase in phases:
            recipes = iter(iter_unique_recipes(phase))
            if scope is not None:
                recipes = iter(cohort_recipes(recipes, scope, main, phase=phase))
            while chunk := list(islice(recipes, 512)):
                yield phase, chunk, metrics

    rows = _bounded_fold_rows(batches(), workers)
    frame = pd.DataFrame(rows, columns=[*RECIPE_COLUMNS, "recipe_id", "data_identity", "pairing_identity",
                                        "n_train", "metric", "value", *(["commit"] if with_commits else [])])
    if frame.empty:
        return frame
    if frame.duplicated(["phase", "recipe_id", "metric", "outer_fold"]).any():
        raise ValueError("Duplicate metric for one outer fold of the same arm")
    by_recipe = frame.groupby(["phase", "recipe_id", "metric"], dropna=False).outer_fold
    frame = frame[by_recipe.transform("nunique").eq(5) & by_recipe.transform("size").eq(5)].copy()
    keys = [c for c in RECIPE_COLUMNS if c != "outer_fold"]
    recipes = frame.groupby([*keys, "metric"], dropna=False).recipe_id.nunique()
    if recipes.gt(1).any():
        raise ValueError("One arm has several complete recipes; select one before exporting: "
                         f"{list(recipes[recipes.gt(1)].index[:3])}")
    for column in ("phase", "dataset_id", "task_type", "model_id", "feature_set", "provider",
                   "encoder", "pca_scope", "probe_view", "metric", "view", "checkpoint_id", "split_id", "recipe_id", "data_identity", "pairing_identity"):
        frame[column] = frame[column].astype("category")
    return frame.reset_index(drop=True)


def _export_arms(cohort, phases):
    """Count eligible study arms only. Optional B4 pairs remain separate evidence."""
    return pd.DataFrame(eligible_arms(a for a in comparison_plan(cohort) if a["phase"] in phases))


def coverage(folds, phases, *, cohort=None, plan=None) -> pd.DataFrame:
    """Planned versus complete (five-fold) comparison arms per phase and predictor."""

    planned = _export_arms(cohort, phases) if plan is None else plan
    providers = planned.provider.dropna().unique()
    planned = planned.groupby(["phase", "model"]).size().rename("planned_arms").reset_index()
    planned = planned.rename(columns={"model": "model_id"})
    if folds.empty:
        return planned.assign(complete_arms=0)
    folds = folds[folds.provider.isna() | folds.provider.isin(providers)]
    keys = [c for c in RECIPE_COLUMNS if c != "outer_fold"]
    counts = folds.groupby(keys, dropna=False, observed=True).outer_fold.nunique()
    done = (counts[counts.eq(5)].reset_index().groupby(["phase", "model_id"], observed=True).size()
            .rename("complete_arms").reset_index())
    return planned.merge(done, on=["phase", "model_id"], how="left").fillna({"complete_arms": 0})


def _gains(head, extra_keys=()):
    group_b.validate_fold_identities(head, extra=extra_keys)
    paired = group_b.fold_gains(head, extra_keys=extra_keys)
    gains = group_b.dataset_gains(paired, extra_keys=extra_keys)
    return paired, gains


CONTRAST_COLUMNS = ["dataset_id", "task_type", "model_id", "representation", "family", "raw_gain",
                    "decision_both_median", "difference"]


def contrasts(gains: pd.DataFrame, *, roster) -> pd.DataFrame:
    """B2 descriptive contrasts per dataset and predictor: the median decision model's "both"
    gain minus each frozen, decision+frozen, decision+TAR, TAR and probe arm (positive = decision
    ahead).
    Without complete decision medians the table is empty (waiting state)."""
    medians = group_b.median_over_decision_models(gains, roster=roster)
    if medians.empty:
        return pd.DataFrame(columns=CONTRAST_COLUMNS)
    reference = medians[medians.representation.eq("decision/both/median")][
        ["dataset_id", "model_id", "raw_gain"]].rename(columns={"raw_gain": "decision_both_median"})
    others = gains[gains.family.isin(["frozen", "tar", "probe"])]
    combined = medians[medians.representation.isin(["decision+frozen/both/median",
                                                     "decision+tar/both/median"])]
    others = pd.concat([others, combined], ignore_index=True)
    out = others.merge(reference, on=["dataset_id", "model_id"], how="inner")
    out["difference"] = out.decision_both_median - out.raw_gain
    return out[CONTRAST_COLUMNS]


def _group_a_frames(*, cohort=None):
    """Group A exports on PROJECT (A1 comparison, A2 stability) when they exist."""
    from decisionlift.evaluations.A import comparison_report, robustness_export

    frames, _ = comparison_report.read_tables(comparison_report.report_config(cohort), cohort=cohort)
    # An absent or superseded A2 leaves model relations partial. Verify the archive's
    # contents before checking its analysis identity so that corruption stops the export.
    found, receipt = study_export.read_export(robustness_export.export_path(cohort),
                                              schema=robustness_export.SCHEMA, tables=robustness_export.TABLES)
    if found and receipt["config_sha256"] == robustness_export.analysis_identity(load_yaml("A2"), cohort):
        frames.update({f"a2_{k}": v for k, v in found.items()})
    return frames


def dataset_properties_and_redundancy(*, roster=None):
    """Label-free properties of every selected dataset and decision redundancy per model."""
    from sklearn.model_selection import KFold

    from decisionlift.api import analysis_entries, load_dataset
    from decisionlift.evaluations.common.moderators import dataset_covariates
    from decisionlift.evaluations.common.row_benefit import block_probabilities, load_decision_block

    main = load_yaml("B1")
    roster = decision_roster() if roster is None else roster
    properties, redundancy = [], []
    for entry in analysis_entries(main):
        dataset = load_dataset(entry, allow_download=False)
        row = dataset_covariates(dataset)
        row["log10_n_rows"] = float(np.log10(row["n_rows"]))
        row["log10_median_text_chars"] = float(np.log10(max(row["median_text_chars"], 1.0)))
        properties.append(row)
        non_text = dataset.features.loc[:, list(dataset.metadata.non_text_columns)]
        # Deployment has no downstream labels to stratify this covariate's folds.
        splitter = KFold(n_splits=5, shuffle=True, random_state=main["random_seed"])
        splits = [{"train": train, "test": test} for train, test in splitter.split(non_text)]
        for provider in roster:
            block, source = load_decision_block(entry["id"], provider, "joint", main)
            if block is None:
                redundancy.append({"dataset_id": entry["id"], "provider": provider, "status": source})
                continue
            matrix = block_probabilities(block, dataset.metadata.task_type, len(dataset.frame))["all_text"]
            frame = non_text.reset_index(drop=True)
            result = group_b.decision_redundancy(frame, matrix, splits,
                                                 task_type=dataset.metadata.task_type)
            redundancy.append({"dataset_id": entry["id"], "provider": provider, "status": "computed",
                               **result})
        print(f"{entry['id']}: properties and redundancy computed", flush=True)
    properties = pd.DataFrame(properties)
    redundancy = pd.DataFrame(redundancy)
    name = "decision_redundancy_r2"
    if "r2" not in redundancy:
        properties[name] = np.nan
    else:
        per_dataset = redundancy.groupby("dataset_id")["r2"].agg(["median", "count"])
        per_dataset = per_dataset["median"].where(per_dataset["count"].eq(len(roster))).rename(name)
        properties = properties.merge(per_dataset.reset_index(), on="dataset_id", how="left")
    return properties, redundancy


def meaning_swap_scores(roster, *, cohort=None):
    """Completed A2/meaning_swap runs (not pilots) of the roster's models under the current
    section configuration: (provider, dataset_id, meaning_following) and a status line."""
    from decisionlift.evaluations.A import meaning_swap

    columns = ["provider", "dataset_id", "meaning_following"]
    rows = [{"provider": body["design"]["provider"], "dataset_id": body["design"]["dataset"],
             "meaning_following": body["summary"]["meaning_following"]}
            for _, body in meaning_swap.completed_receipts(roster, cohort=cohort)]
    table = pd.DataFrame(rows, columns=columns)
    if table.empty:
        return table, "not_available: no completed A2/meaning_swap run of the roster under the current section"
    table["meaning_following"] = pd.to_numeric(table.meaning_following, errors="coerce")
    return table, f"available: {len(table)} model-dataset runs"


def b6_tables(gains, head, *, roster, properties, redundancy, group_a, measured, meaning=None,
              meaning_status=None, cfg=None) -> dict[str, pd.DataFrame]:
    """Every B6 analysis table from the B1-B6 dataset gains and the label-free inputs.

    `group_a` holds the A1 comparison and A2 (``a2_*``) export tables; `measured` the
    row-benefit cohorts; `meaning` the optional A2/meaning_swap scores.
    """
    from study.group_b_views import row_cohort_cells

    cfg = load_yaml("B6") if cfg is None else cfg
    per_dataset = group_b.model_dataset_diagnostics(
        group_a.get("quality"), group_a.get("output_shape"), group_a.get("loo_consensus"),
        group_a.get("a2_mode_effects"), meaning)
    properties = properties.drop(columns=list(group_b.A1_PROPERTIES), errors="ignore").merge(
        group_b.a1_dataset_properties(per_dataset, roster=roster), on="dataset_id", how="left")
    diagnostics = group_b.model_diagnostics(
        group_a.get("quality"), group_a.get("output_shape"), group_a.get("loo_consensus"),
        group_a.get("model_profile"), group_a.get("a2_mode_effects"), meaning)
    fixed = dict(properties=properties, redundancy=redundancy, model_diagnostics=diagnostics,
                 model_dataset_diagnostics=per_dataset, column_importance=group_b.text_column_importance(head),
                 row_cohorts=row_cohort_cells(measured, roster=roster, headline_folds=head))
    return fixed | _b6_analysis(gains, roster, cfg, fixed, meaning_status)


def _b6_analysis(gains, roster, cfg, fixed, meaning_status):
    """Recompute every gain-dependent B6 result using the measurements frozen with these gains."""
    properties, redundancy = fixed["properties"], fixed["redundancy"]
    diagnostics, per_dataset = fixed["model_diagnostics"], fixed["model_dataset_diagnostics"]
    mod, rule = cfg["moderators"], cfg["predict_in_advance"]
    stats = dict(n_permutations=mod["n_permutations"], seed=mod["seed"], min_units=mod["min_datasets"])
    medians = group_b.median_over_decision_models(gains, roster=roster)
    contrasts = group_b.contrast_gains(gains, medians, cfg["contrasts"])
    lodo = dict(input_sets=rule["input_sets"], alpha=rule["alpha"], threshold=rule["use_threshold"],
                n_shuffles=rule["n_shuffles"], seed=rule["seed"], value=rule["outcome"])
    predictions, summaries = [], []
    for (name, model), group in contrasts.groupby(["contrast", "model_id"], sort=True):
        rows, summary = group_b.lodo_input_sets(group, properties, **lodo)
        tag = dict(contrast=name, representation=group.representation.iloc[0], model_id=model)
        predictions.append(rows.assign(**tag))
        summaries.append(summary.assign(**tag))
    prediction_columns = ["dataset_id", "actual", "predicted", "input_set", "claim", "outcome", "contrast",
                          "representation", "model_id"]
    summary_columns = ["input_set", "claim", "outcome", "properties", "excluded_datasets", "datasets",
                       "status", "contrast", "representation", "model_id"]
    predictions = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(columns=prediction_columns)
    summaries = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame(columns=summary_columns)
    primary = cfg["primary_contrast"]
    cells = gains[gains.representation.str.startswith(rule["per_model"]["arm_prefix"])
                  & ~gains.representation.str.endswith("/median")].copy()
    cells["provider"] = cells.representation.str.split("/").str[2]
    cells = cells[cells.provider.isin(roster)]
    per_model = group_b.model_level_properties(properties, redundancy, per_dataset, roster=roster)
    model_rows, model_summary = [], []
    for model, group in cells.groupby("model_id", sort=True):
        rows, summary = group_b.lodo_input_sets(group, per_model, on=("dataset_id", "provider"), **lodo)
        model_rows.append(rows.assign(model_id=model))
        model_summary.append(summary.assign(model_id=model))
    usefulness = group_b.per_model_usefulness(gains, datasets=properties)
    unavailable = {"meaning_following": meaning_status} if meaning_status else None
    tables = dict(
        contrast_gains=contrasts,
        associations=group_b.dataset_associations(contrasts, properties, primary=mod["primary"],
                                                  primary_contrast=primary, n_boot=mod["n_boot"], **stats),
        model_usefulness=usefulness,
        model_relations=group_b.model_relations(usefulness, diagnostics, decision_gains=gains, datasets=properties,
                                                dataset_diagnostics=per_dataset, n_boot=mod["n_boot"], **stats),
        dataset_model_associations=group_b.dataset_model_associations(
            gains, per_dataset, diagnostics=cfg["dataset_model"]["diagnostics"], roster=roster,
            n_permutations=mod["n_permutations"], n_boot=mod["n_boot"], seed=mod["seed"],
            min_units=cfg["dataset_model"]["min_models_per_dataset"], min_datasets=mod["min_datasets"],
            unavailable=unavailable),
        lodo_predictions=predictions[predictions.contrast.eq(primary)].reset_index(drop=True),
        lodo=summaries[summaries.contrast.eq(primary)].reset_index(drop=True),
        lodo_contrast_predictions=predictions[predictions.contrast.ne(primary)].reset_index(drop=True),
        lodo_contrasts=summaries[summaries.contrast.ne(primary)].reset_index(drop=True),
        lodo_per_model_predictions=pd.concat(model_rows, ignore_index=True) if model_rows else pd.DataFrame(
            columns=["dataset_id", "provider", "actual", "predicted", "input_set", "claim", "outcome", "model_id"]),
        lodo_per_model=pd.concat(model_summary, ignore_index=True) if model_summary else pd.DataFrame(
            columns=["input_set", "claim", "outcome", "properties", "excluded_datasets", "datasets", "status",
                     "model_id"]),
    )

    for table in tables.values():
        if isinstance(table, pd.DataFrame) and "q_value_bh" in table:
            table["reject_bh"] = table.q_value_bh.le(mod["fdr_level"]).astype("boolean").where(table.q_value_bh.notna())
    return tables


def native_decision_gains(folds):
    """Change upon adding decision answers to the same native-text system."""
    native = folds[folds.phase.eq("B4")] if not folds.empty else folds
    head = group_b.headline(native)
    if head.empty or not head.feature_set.eq("original_features_plus_both").any():
        return pd.DataFrame(columns=["dataset_id", "task_type", "model_id", "provider", "baseline", "score", "gain"])
    head.loc[head.feature_set.eq("original_features"), "representation"] = "baseline"
    _, gains = _gains(head)
    gains = gains.rename(columns={"augmented": "score", "raw_gain": "gain"})
    gains["provider"] = gains.representation.str.removeprefix("native+decision/")
    return gains


def _gain_tables(study, gains, roster, plan, cfg, *, b5_cfg=None, cohort=None):
    """Derive the same summaries and curves from fresh or archived paired means."""
    settings = cfg["group_b"]
    boot = settings["bootstrap"]
    if boot["unit"] != "dataset":
        raise ValueError("Group B summaries require dataset resampling")
    summary_options = dict(n_boot=boot["n_boot"], seed=boot["seed"], tie=settings["tie_tolerance"])
    tables = {"dataset_gains": gains}
    if study == "B5":
        from decisionlift.evaluations.common import data_efficiency

        b5_cfg = b5_cfg or data_efficiency.config()
        sizes = data_efficiency.over_draws(gains, cfg=b5_cfg)
        # Two fixed cohorts (main: all datasets at the main sizes; extended: the configured
        # datasets at all sizes), so no curve changes its dataset membership along the x-axis.
        curves = (data_efficiency.cohort_gains(sizes, b5_cfg["curves"], cohort=cohort)
                  if not sizes.empty else sizes)
        tables.update(summary=group_b.summarize(
            curves, keys=("curve", "model_id", "representation", "training_size"), **summary_options)
            if not curves.empty else curves,
            size_gains=sizes, pooled_raw=data_efficiency.pooled_curve_by_family(curves),
            pooled_share=data_efficiency.pooled_curve(curves, outcome="headroom_share"),
            slopes=data_efficiency.gain_slopes(sizes, cfg=b5_cfg),
            dropped_sizes=data_efficiency.dropped_sizes(gains, cfg=b5_cfg, cohort=cohort))
        return tables
    # Resolve the planned dataset set per predictor and representation. Future
    # panels may intentionally omit a dataset for only some representations.
    if "model_id" not in plan:
        plan["model_id"] = plan["model"]
    expected = {}
    for item in plan.to_dict("records"):
        representation = group_b.representation(item)
        model, dataset = item["model_id"], item["dataset_id"]
        expected.setdefault((model, representation), set()).add(dataset)
        if item.get("provider") in roster and group_b.family(representation) in group_b.DECISION_FAMILIES:
            median = representation.rsplit("/", 1)[0] + "/median"
            expected.setdefault((model, median), set()).add(dataset)
    summary_options["expected_datasets"] = expected
    tables["summary"] = group_b.summarize(gains, **summary_options)
    if study == "B1" or study in REPRESENTATION_STUDIES:
        medians = group_b.median_over_decision_models(gains, roster=roster)
        tables["median_gains"] = medians
        if study == "B1":
            tables["median_summary"] = group_b.summarize(medians, **summary_options)
    return tables


def _require_b5_panel(folds, plan):
    """Every planned B5 arm needs its own five test folds and both promised scores."""
    keys = ["phase", "dataset_id", "model_id", "feature_set", "provider", "view", "encoder",
            "pca_scope", "pca_components", "probe_view", "training_size", "draw"]
    # Optional settings can be all null in a cohort. Align their dtypes before joining.
    expected = plan.rename(columns={"model": "model_id"}).reindex(columns=keys).astype(object)
    expected["view"] = expected["view"].fillna("main")
    arms = folds[[*keys, "recipe_id", "task_type"]].drop_duplicates().astype(object)
    if (expected.empty or len(arms) != len(expected) or arms.duplicated(keys).any()
            or expected.duplicated(keys).any() or len(arms.merge(expected, on=keys)) != len(expected)):
        raise ValueError("B5 completed recipes differ from the planned inputs, sizes or draws")
    tasks = folds.task_type.astype(object)
    headline = tasks.map(HEADLINES)
    proper = np.where(tasks.eq("regression"), "rmse", "log_loss")
    if (len(folds) != len(expected) * 5 * 2 or not folds.outer_fold.isin(range(5)).all()
            or not folds.n_train.eq(folds.training_size).all() or folds.recipe_id.isna().any()
            or folds.duplicated(["recipe_id", "outer_fold", "metric"]).any()
            or headline.isna().any() or not (folds.metric.eq(headline) | folds.metric.eq(proper)).all()
            or not np.isfinite(folds.value.to_numpy(dtype=float)).all()):
        raise ValueError("B5 requires one finite headline and proper score for every planned test fold")


def build_tables(study, folds, *, cohort=None, publishing=False) -> dict[str, pd.DataFrame]:
    cfg = load_yaml("B6")
    roster = decision_roster(cohort)
    folds = folds[folds.provider.isna() | folds.provider.isin(roster)]
    head = group_b.headline(folds)
    phases = STUDIES[study]["phases"]
    plan = _export_arms(cohort, phases)
    if study == "B5" and publishing:
        _require_b5_panel(folds, plan)
    tables = {"coverage": coverage(folds, phases, cohort=cohort, plan=plan), "folds": folds}
    _, gains = _gains(head, extra_keys=("training_size", "draw") if study == "B5" else ())
    if study == "B6":  # refit arms enter only the column importance
        gains = gains[gains.family.ne("without_text")].reset_index(drop=True)
    tables.update(_gain_tables(study, gains, roster, plan, cfg, cohort=cohort))
    if study == "B4":
        tables["native_decision_gains"] = native_decision_gains(folds)
    if study == "B1" or study in REPRESENTATION_STUDIES:
        from decisionlift.api import discover

        tasks = {name: plugin.meta.task_type for name, plugin in discover("datasets").items()}
        # A local study can supply a comparison plan for a dataset outside the catalogue.
        for dataset, task in folds[["dataset_id", "task_type"]].drop_duplicates().itertuples(index=False, name=None):
            if pd.isna(task) or tasks.setdefault(dataset, task) != task:
                raise ValueError(f"Inconsistent task type for {dataset}")
        planned = plan[plan.provider.isin(roster)].copy()
        planned["task_type"] = planned.dataset_id.map(tasks)
        if planned.task_type.isna().any():
            raise ValueError("A planned dataset has no registered or measured task type")
        planned["mode"] = [group_b.representation(a).rsplit("/", 1)[0] for a in planned.to_dict("records")]
        planned = planned[planned["mode"].str.split("/").str[0].isin(group_b.DECISION_FAMILIES)]
        tables["median_roster_gaps"] = group_b.roster_gaps(gains, roster=roster, planned=planned)
    if study in REPRESENTATION_STUDIES:
        from decisionlift.evaluations.B import complementarity

        families = {"embedding"} if study == "B2" else {"tar", "probe"}
        pairs, _ = complementarity.summaries(cohort=cohort, headline_folds=head, families=families)
        pairs = pairs[pairs.provider.isin(roster)] if not pairs.empty else pairs
        tables.update(contrasts=contrasts(gains, roster=roster) if not gains.empty else gains,
                      complementarity_pairs=pairs,
                      complementarity_summary=complementarity.complementarity_summary(pairs, roster=roster)
                      if not pairs.empty else pd.DataFrame())
    elif study == "B6":
        from decisionlift.evaluations.common.row_benefit import summaries

        properties, redundancy = dataset_properties_and_redundancy(roster=roster)
        meaning, meaning_status = meaning_swap_scores(roster, cohort=cohort)
        measured, _ = summaries(cohort=cohort)
        tables.update(b6_tables(gains, head, roster=roster, properties=properties, redundancy=redundancy,
                                group_a=_group_a_frames(cohort=cohort), measured=measured, meaning=meaning,
                                meaning_status=meaning_status, cfg=cfg))
    return tables


def _parquet_safe(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].map(
                lambda v: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v)
    return frame


def b5_config(receipt):
    """Use the declared budget grid of the verified export, even for an incomplete campaign."""
    from decisionlift.evaluations.common import data_efficiency

    version = receipt.get("b5_version")
    if version is None or version == versions("B5")["B5"]:
        return data_efficiency.config()
    return data_efficiency.legacy_config(version=version)


def _reanalyse(study, frames, receipt, cohort):
    """Rebuild dependent statistics from paired means without the original compute environment."""
    gains = frames["dataset_gains"]
    if gains.empty:
        return frames
    share = headroom_share(gains.augmented, gains.baseline)
    if np.array_equal(share, gains.headroom_share.to_numpy(float), equal_nan=True):
        return frames
    gains = gains.assign(headroom_share=share)
    cfg = load_yaml("B6")
    roster = decision_roster(cohort)
    phases = STUDIES[study]["phases"]
    plan = None if study == "B5" else _export_arms(cohort, phases)
    derived = _gain_tables(study, gains, roster, plan, cfg, cohort=cohort,
                           b5_cfg=b5_config(receipt) if study == "B5" else None)
    if study == "B6":
        prior = frames["dataset_model_associations"]
        statuses = prior.loc[prior.diagnostic.eq("meaning_following"), "status"]
        missing = next((s for s in statuses if str(s).startswith("not_available")), None)
        derived.update(_b6_analysis(gains, roster, cfg, frames, missing))
    # Keep raw folds, coverage, complementarity measurements and diagnostics byte-sourced
    # from the verified archive. Only derived frames exist in this process.
    return frames | derived


# The first study hashed all six configs for each archive. The following exact
# pairs differ only in the inclusion of B6's forecasting settings. Bind both
# digests so changing any input to the measured study still invalidates the file.
# Deliberately exclude B6, whose derived tables require a fresh export.
_PRIOR_STUDY_IDENTITIES = {
    # B1
    "2469191a893cc6afab108b61b4087324e70ed33520ccfa4d21905b4c4ae3b12f":
        "2d8442be8d88e442ded6f36aafc8f5e33e6bcf351985224dedeca858075c4658",
    # B2
    "1b66b2d0779a40e75b04a05db071041dbb63ae7599e3b2484ffb73b8d32bf525":
        "1caed67372e5dbcf0afc2ea92fb1d4bf037de91c7859c01d1cc76a75085403b5",
    # B3
    "b389a6e2207e731424566733acb04e1f669efb86b90a3af78f5f7158d3c22cac":
        "3265e774f416f7c76c6cb505a6eb8e5e02340dc136bf07be5d2c88c70aad50b6",
    # B4
    "0bb59b9d3b71d6b2477e5460a573cab27e6c6e86c1de3d9645443a666c6f563f":
        "728f94dc1457aa5abdc3ec52bb1d2f5a5eed69289e3ad9bea310728de28f4c4c",
    # B5 edition 1
    "528f76f3b1c54bf9a431389e32c294fe8b756677e6270a6d61db8afe15409225":
        "e947d76e4fa2e4ba515614b93b405ec53218baa4bdde39764b22945179e021b2",
    # B5 edition 2
    "41f57ecf6fd0720e4bd3e87b14bd90b4fee30cd62a897a2bfabc2500b151a4ea":
        "ec863dcc92e34a5c387ce89ff4d02a73499c3b6a8dd4f053294545f9460df036",
    # B5 edition 3
    "2fc7ef397f06835e59adf8b417015167b8424b8b9ebaa18a8c7e6eaaaae820b6":
        "d017b30fcce422efcca16a65e2d7e5b09364daa5f85a5ccb2247998a0f35fc29",
}


def read(study, target=None, *, cohort=None, original=False):
    """Verify one archive. By default replay older ratios in memory. `original` returns the frozen tables."""
    source = target or export_path(study, cohort)
    frames, receipt = study_export.read_export(source, schema=SCHEMA, tables=tables_for(study))
    if not frames:
        return frames, receipt
    identity = receipt["config_sha256"]
    current = versions("B5")["B5"]
    for version in (current, *range(1, current)):
        expected = analysis_identity(study, cohort, b5_version=version)
        if identity == expected or _PRIOR_STUDY_IDENTITIES.get(expected, expected) == identity:
            break
    else:
        raise ValueError(f"{Path(source).name}: configuration differs from this checkout")
    if study == "B5":
        recorded = (receipt.get("run") or {}).get("versions", {}).get("B5", version)
        if type(recorded) is not int or recorded != version:
            raise ValueError("B5 archive version disagrees with its verified configuration")
        receipt["b5_version"] = version
    if original:
        return frames, receipt
    if receipt.get("headroom_rule") not in (None, HEADROOM_RULE):
        raise ValueError(f"Unknown headroom rule in {Path(source).name}")
    if "headroom_rule" not in receipt:
        frames = _reanalyse(study, frames, receipt, cohort)
    receipt["analysis_headroom_rule"] = HEADROOM_RULE
    # Derive from the verified folds so legacy native-only archives stay readable.
    if study == "B4" and frames:
        frames["native_decision_gains"] = native_decision_gains(frames["folds"])
    return frames, receipt


def preserve_previous_b5(source, *, cohort=None):
    """Keep each historical B5 ZIP intact before a new edition takes its standard filename."""
    import shutil

    from decisionlift.api import atomic_output

    source = Path(source)
    if not source.exists():
        return None
    _, receipt = read("B5", target=source, cohort=cohort, original=True)
    version = receipt.get("b5_version")
    if version == versions("B5")["B5"]:
        return None
    if version not in (1, 2):
        raise ValueError(f"Cannot replace an unverified B5 archive at {source}")
    frozen = source.parent / "archive" / f"v{version}" / source.name
    if not frozen.exists():
        with atomic_output(frozen) as candidate:
            shutil.copyfile(source, candidate)
            if file_sha256(candidate) != receipt["sha256"]:
                raise ValueError("The original B5 archive changed while being preserved")
    if file_sha256(frozen) != receipt["sha256"]:
        raise ValueError(f"The frozen B5 archive differs from the original at {source}")
    return frozen


def build(study, *, cohort=None):
    study_export.require_export_allocation(f"Group B {study}")
    metrics = B5_METRICS if study == "B5" else None
    folds = collect_folds(STUDIES[study]["phases"], metrics=metrics, cohort=cohort_name(cohort),
                          workers=min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", 1))), with_commits=True)
    if folds.empty:
        raise ValueError(f"No complete five-fold arm exists for {study}")
    commits = list(folds.pop("commit").unique())
    prepared = build_tables(study, folds, cohort=cohort, publishing=True)
    tables = {name: _parquet_safe(frame) for name, frame in prepared.items()}
    missing = set(tables_for(study)) - set(tables)
    if missing:
        raise ValueError(f"{study} export lacks tables: {sorted(missing)}")
    if study == "B5":
        coverage = tables["coverage"]
        if coverage.empty or not coverage.complete_arms.eq(coverage.planned_arms).all():
            raise ValueError("A partial B5 edition cannot replace the reviewed archive")
        preserve_previous_b5(export_path(study, cohort), cohort=cohort)
    target = study_export.write_export(
        export_path(study, cohort), {name: tables[name] for name in tables_for(study)}, schema=SCHEMA,
        identity=analysis_identity(study, cohort), origin=study_export.job_origin(),
        extra={"study": study, "headlines": HEADLINES, "headroom_rule": HEADROOM_RULE, **cohort_record(cohort)},
        run=run_identity(*study_version_names(study)), commits=commits)
    print(f"{target}  SHA256 {file_sha256(target)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, choices=tuple(STUDIES))
    parser.add_argument("--cohort", metavar="COHORT")
    args = parser.parse_args()
    build(args.study, cohort=args.cohort)


if __name__ == "__main__":
    main()


def median_summary(frames) -> pd.DataFrame:
    """Per-arm summary plus the median-over-decision-models rows (notebooks)."""
    medians = frames.get("median_gains")
    extra = frames.get("median_summary")
    if extra is None and medians is not None and not medians.empty:
        # A missing model removes its table from a complete-roster median. Keep
        # that table in the denominator even when no gain survived there.
        expected = {(model, view): set(rows.dataset_id)
                    for (model, view), rows in medians.groupby(["model_id", "representation"], observed=True)}
        gaps = frames.get("median_roster_gaps")
        if gaps is not None:
            for row in gaps.itertuples(index=False):
                expected.setdefault((row.model_id, row.mode + "/median"), set()).add(row.dataset_id)
        extra = group_b.summarize(medians, expected_datasets=expected)
        if gaps is None:
            extra["complete_panel"] = False  # No evidence for omitted datasets.
    return pd.concat([frames["summary"], extra], ignore_index=True)
