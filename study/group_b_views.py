"""Derived Group B tables for the B notebooks' figures (descriptive; nothing is fitted here).

Every function reads the tables of one `benchmark_export` ZIP (or several) and returns a tidy
frame for the paper figures in `study/notebook_views/`. No result selects a winner: decision models
enter either one by one or as the per-dataset median over the whole configured roster
(`benchmark_export.decision_roster`). Units follow `group_b`: raw gains stay inside one task
family (classification: ROC-AUC or macro AUC; regression: R^2) and only the headroom share is
pooled over all 18 datasets. Dataset intervals resample datasets (percentile bootstrap);
fold-level win rates use `fold_wins` (dataset-cluster bootstrap), with each predictor's five
folds as separate cells of the same dataset when predictors are pooled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from decisionlift.evaluations.common import gains as group_b

MODES = ("per_column", "joint", "both")
N_BOOT = group_b.N_BOOT
SEED = group_b.SEED
WIN_RESAMPLES = 10_000
#: Arm order of every Group B figure: no text, decision, frozen, label-trained, native.
FAMILY_ORDER = ("baseline", "structured", "decision", "decision+frozen", "decision+tar", "frozen", "probe",
                "tar", "native")


def with_family(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(task_family=frame.task_type.map(group_b.task_family))


def decision_rows(gains: pd.DataFrame, *, family="decision") -> pd.DataFrame:
    """Split at the final slash so a combined arm keeps its encoder in the mode."""
    data = gains[gains.representation.str.startswith(f"{family}/") & ~gains.representation.str.endswith("/median")]
    parts = data.representation.str.rsplit("/", n=1)
    return data.assign(mode=parts.str[0].str.removeprefix(f"{family}/"), provider=parts.str[1])


def _paper_predictors(phase="B1") -> tuple[str, ...]:
    from decisionlift.api import load_yaml

    return tuple(load_yaml(phase)["candidate_models"])


def text_column_counts() -> dict[str, int]:
    """Text columns per selected dataset (catalog metadata; label-free)."""
    from decisionlift.api import analysis_entries, load_yaml

    return {e["id"]: int(e["paper_summary"]["text_columns"])
            for e in analysis_entries(load_yaml("B1"))}


def dataset_rows() -> dict[str, int]:
    """Rows per selected dataset (catalog metadata)."""
    from decisionlift.api import analysis_entries, load_yaml

    return {e["id"]: int(e["paper_summary"]["rows"])
            for e in analysis_entries(load_yaml("B1"))}


def _spread(frame, keys, outcome):
    """Median over predictors with the predictor range (min, max)."""
    return with_family(frame).groupby([*keys, "task_type", "task_family"], as_index=False).agg(
        value=(outcome, "median"), low=(outcome, "min"), high=(outcome, "max"),
        predictors=("model_id", "nunique"))


# ----------------------------------------------------------------------- B1: per model


def model_gains(gains: pd.DataFrame, *, roster, outcome="raw_gain", modes=MODES) -> pd.DataFrame:
    """Per dataset x decision model x view: median gain over predictors and its range."""
    data = decision_rows(gains)
    data = data[data.provider.isin(roster) & data["mode"].isin(modes)]
    return _spread(data, ["dataset_id", "provider", "mode"], outcome)


def _bootstrap(values, *, n_boot=N_BOOT, seed=SEED, statistic=np.mean):
    from decisionlift.results.metrics import dataset_bootstrap

    return dataset_bootstrap(values, statistic=statistic, resamples=n_boot, seed=seed)


def _ranked_decisions(gains, roster, mode, outcome, *, shared=False):
    """Rank complete finite rosters, optionally on a common dataset panel across predictors."""
    if gains.empty:
        return gains.copy()
    roster = set(roster)
    data = decision_rows(gains)
    data = data[data["mode"].eq(mode) & data.provider.isin(roster)]
    keys = ["dataset_id", "model_id"]
    if data.duplicated([*keys, "provider"]).any():
        raise ValueError("Duplicate decision-model gain within a dataset and predictor")
    predictors = data.model_id.nunique()
    data = data[np.isfinite(data[outcome].to_numpy(dtype=float, na_value=np.nan))]
    complete = data.groupby(keys).provider.transform("nunique").eq(len(roster))
    data = data[complete]
    if shared:
        data = data[data.groupby("dataset_id").model_id.transform("nunique").eq(predictors)]
    return data.assign(rank=data.groupby(keys)[outcome].rank(ascending=False, method="average"))


def model_ranks(gains: pd.DataFrame, *, roster, mode="both", outcome="raw_gain", n_boot=N_BOOT,
                seed=SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank of every decision model within each dataset (1 = largest gain).

    Ranks are taken within dataset x predictor (ties share the mean rank) over cells where the
    whole roster is present, then averaged over predictors. Returns (per dataset ranks, per
    model mean rank over datasets with a dataset-bootstrap 95% interval).
    """
    data = _ranked_decisions(gains, roster, mode, outcome)
    if data.empty:
        return (pd.DataFrame(columns=["dataset_id", "task_type", "task_family", "provider", "rank", "predictors"]),
                pd.DataFrame(columns=["provider", "mean_rank", "median_rank", "rank_ci_low", "rank_ci_high", "datasets"]))
    keys = ["dataset_id", "task_type", "task_family", "provider"]
    per = with_family(data).groupby(keys, as_index=False, observed=True).agg(
        rank=("rank", "mean"), predictors=("model_id", "nunique"))
    rows = []
    for provider, group in per.groupby("provider"):
        low, high = _bootstrap(group["rank"], n_boot=n_boot, seed=seed)
        rows.append({"provider": provider, "mean_rank": float(group["rank"].mean()),
                     "median_rank": float(group["rank"].median()), "rank_ci_low": low,
                     "rank_ci_high": high, "datasets": int(group.dataset_id.nunique())})
    summary = pd.DataFrame(rows).sort_values(["mean_rank", "provider"]).reset_index(drop=True)
    return per, summary


def predictor_rank_agreement(gains: pd.DataFrame, *, roster, mode="both", outcome="raw_gain"):
    """Kendall tau_b between predictors of the decision-model ranking (mean within-dataset rank).

    Returns a long table (predictor_a, predictor_b, tau_b, models) over complete roster cells.
    """
    from scipy.stats import kendalltau

    data = _ranked_decisions(gains, roster, mode, outcome, shared=True)
    if data.empty:
        return pd.DataFrame(columns=["predictor_a", "predictor_b", "tau_b", "models", "datasets"])
    table = data.pivot_table(index="provider", columns="model_id", values="rank", aggfunc="mean")
    rows = []
    for a in table.columns:
        for b in table.columns:
            tau = kendalltau(table[a], table[b]).statistic if a != b else 1.0
            rows.append({"predictor_a": a, "predictor_b": b, "tau_b": float(tau),
                         "models": len(table), "datasets": int(data.dataset_id.nunique())})
    return pd.DataFrame(rows)


def view_contrasts(gains: pd.DataFrame, *, roster, text_columns: dict) -> pd.DataFrame:
    """Per dataset x decision model: joint - per column and both - per column (raw gain, median
    over predictors of the fold-mean difference). Only datasets with >= 2 text columns; with
    one text column the three views are the same block by construction."""
    roster = set(roster)
    predictors = _paper_predictors()
    data = decision_rows(gains)
    data = data[data.provider.isin(roster) & data.model_id.isin(predictors)
                & data.dataset_id.map(text_columns).fillna(0).ge(2)]
    if data.empty:
        return pd.DataFrame()
    if data.groupby("dataset_id").task_type.nunique().gt(1).any():
        raise ValueError("Answer views disagree on the task type")
    keys = ["dataset_id", "task_type", "model_id", "provider"]
    if data.groupby(keys).baseline.nunique(dropna=False).gt(1).any():
        raise ValueError("Answer views use different structured baselines")
    if data.duplicated([*keys, "mode"]).any():
        raise ValueError("Duplicate score for one answer view")
    wide = data.pivot(index=keys, columns="mode", values="raw_gain").reindex(columns=MODES)
    wide = wide[np.isfinite(wide.to_numpy(float)).all(axis=1)].reset_index()
    complete = wide.groupby("dataset_id").provider.transform("size").eq(len(roster) * len(predictors))
    wide = wide[complete]
    if wide.empty:
        return pd.DataFrame()
    long = pd.concat([wide.assign(contrast=f"{view}_minus_per_column",
                                  difference=wide[view] - wide["per_column"])
                      for view in ("joint", "both")], ignore_index=True)
    return _spread(long, ["dataset_id", "provider", "contrast"], "difference")


# ----------------------------------------------------------------- fold-level win rates


def fold_long(folds: pd.DataFrame) -> pd.DataFrame:
    """Headline fold scores with a representation label (categories made plain)."""
    return group_b.headline(folds)


def median_fold_scores(head: pd.DataFrame, *, roster, modes=MODES, family="decision") -> pd.DataFrame:
    """Fold-level score of the median decision model: per dataset x predictor x fold, the median
    over ALL roster models' fold scores (cells lacking any roster model are dropped)."""
    data = decision_rows(head, family=family)
    roster = set(roster)
    keep_mode = data["mode"].isin(modes) | data["mode"].str.split("/").str[0].isin(modes)
    data = data[data.provider.isin(roster) & keep_mode].copy()
    if data.empty:
        return data
    keys = ["dataset_id", "task_type", "model_id", "checkpoint_id", "split_id", "outer_fold", "mode"]
    group_b.validate_fold_identities(data)
    if "pairing_identity" in data:
        keys.append("pairing_identity")
    if data.duplicated([*keys, "provider"]).any():
        raise ValueError("Duplicate decision-model score within a fold")
    data["value"] = data.value.where(np.isfinite(data.value.to_numpy(float)))
    out = data.groupby(keys, as_index=False).agg(value=("value", "median"), models=("value", "count"))
    out = out[out.models.eq(len(roster))]
    out["representation"] = f"{family}/" + out["mode"] + "/median"
    return out.drop(columns=["mode", "models"])


def _scores(head, learners, *, model=None):
    """Long (dataset, cell, learner, score) frame; pooled predictors become separate cells."""
    data = head[head.representation.isin(learners)]
    if model is not None:
        data = data[data.model_id.eq(model)]
    group_b.validate_fold_identities(data)
    return pd.DataFrame({"dataset_id": data.dataset_id.astype(str),
                         "outer_fold": data.model_id.astype(str) + ":" + data.outer_fold.astype(str),
                         "learner": data.representation, "score": data.value.astype(float)})


def fold_win_rates(head: pd.DataFrame, learners, *, versus="baseline", by_predictor=True,
                   resamples=WIN_RESAMPLES, seed=0) -> pd.DataFrame:
    """Fold-level win rate of each learner against `versus` (higher headline = better).

    One row per learner and predictor (``model_id``) and one pooled row (``model_id = "all"``)
    whose cells are dataset x predictor x fold; every interval resamples datasets.
    """
    from decisionlift.evaluations.B import fold_wins

    rows = []
    models = sorted(set(head.model_id)) if by_predictor else []
    for model in [*models, None]:
        frame = _scores(head, [*learners, versus], model=model)
        for learner in learners:
            if learner not in set(frame.learner) or versus not in set(frame.learner):
                continue
            try:
                result = fold_wins.fold_win_rate(frame, learner=learner, versus=versus,
                                                 higher_is_better=True, resamples=resamples, seed=seed)
            except ValueError as error:
                if not str(error).startswith("No complete (dataset, fold) cell"):
                    raise
                continue
            rows.append({"model_id": model or "all", **result})
    return pd.DataFrame(rows)


def pairwise_win_rates(head: pd.DataFrame, learners, *, resamples=WIN_RESAMPLES, seed=0) -> pd.DataFrame:
    """Fold-level win rate of every ordered learner pair, pooled over predictors."""
    from decisionlift.evaluations.B import fold_wins

    frame = _scores(head, learners)
    rows = []
    for a in learners:
        for b in learners:
            if a == b or not {a, b} <= set(frame.learner):
                continue
            try:
                rows.append(fold_wins.fold_win_rate(frame, learner=a, versus=b, higher_is_better=True,
                                                    resamples=resamples, seed=seed))
            except ValueError as error:
                if not str(error).startswith("No complete (dataset, fold) cell"):
                    raise
    return pd.DataFrame(rows)


def model_pama(head: pd.DataFrame, *, roster, mode="both", resamples=WIN_RESAMPLES, seed=0) -> pd.DataFrame:
    """PAMA over the decision models of one view, cells = dataset x predictor x fold."""
    from decisionlift.evaluations.B import fold_wins

    learners = [f"decision/{mode}/{p}" for p in roster]
    frame = _scores(head, learners)
    if frame.empty:
        return pd.DataFrame()
    if set(frame.learner) != set(learners) or len(learners) < 2:
        return pd.DataFrame()
    try:
        table = fold_wins.pama(frame, higher_is_better=True, learners=learners, resamples=resamples, seed=seed)
    except ValueError as error:
        if str(error).startswith("No complete (dataset, fold) cell"):
            return pd.DataFrame()
        raise
    return table.assign(provider=table.learner.str.rsplit("/", n=1).str[-1])


# --------------------------------------------------------------------- B2: paired views


def combined_gains(frames: dict) -> pd.DataFrame:
    """Single-arm dataset gains plus the median-over-models rows of one export."""
    parts = [frames.get("dataset_gains"), frames.get("median_gains")]
    parts = [p for p in parts if p is not None and not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def answer_increments(gains: pd.DataFrame, phase: str) -> pd.DataFrame:
    """Extra gain over E5-small, pairing *before* any reduction over predictors.

    The export already takes the median over the full decision roster within a
    dataset and predictor. Subtract the matching E5-only score in raw units,
    retaining near-perfect baselines and losses.
    """
    reference, augmented = {
        "B2": ("frozen/e5_small_v2/per_column32", "decision+frozen/both/median"),
        "B3": ("tar/e5_small_v2_tar/per_column32", "decision+tar/both/median"),
    }[phase]
    if gains.empty:
        return pd.DataFrame()
    keys = ["dataset_id", "task_type", "model_id"]
    arms = gains.loc[gains.representation.isin([reference, augmented])]
    if arms.representation.nunique() != 2:
        return pd.DataFrame()
    pairs = arms.pivot(index=keys, columns="representation", values=["raw_gain", "baseline"])
    pairs = pairs[np.isfinite(pairs).all(axis=1)]
    if not np.allclose(pairs["baseline"][reference], pairs["baseline"][augmented], rtol=0, atol=1e-12):
        raise ValueError(f"{phase} arms disagree on the structured baseline")
    scores = pairs["raw_gain"].add(pairs["baseline"]).rename(
        columns={reference: "embedding", augmented: "with_answers"})
    scores["increment"] = pairs["raw_gain"][augmented] - pairs["raw_gain"][reference]
    return with_family(scores.rename_axis(columns=None).reset_index())


def paired_gains(gains: pd.DataFrame, *, x, y, outcome="raw_gain") -> pd.DataFrame:
    """Per dataset: arm `y` against arm `x` (median over predictors, with predictor ranges),
    pairing the two arms within each predictor first."""
    keep = gains[gains.representation.isin([x, y])]
    wide = keep.pivot_table(index=["dataset_id", "task_type", "model_id"], columns="representation",
                            values=outcome).reset_index()
    if x not in wide or y not in wide:
        return pd.DataFrame()
    wide = wide.dropna(subset=[x, y])
    out = with_family(wide).groupby(["dataset_id", "task_type", "task_family"], as_index=False).agg(
        x=(x, "median"), x_low=(x, "min"), x_high=(x, "max"),
        y=(y, "median"), y_low=(y, "min"), y_high=(y, "max"), predictors=("model_id", "nunique"))
    return out.assign(x_representation=x, y_representation=y)


def arm_widths(folds: pd.DataFrame, *, roster, incremental=False) -> pd.DataFrame:
    """Total predictor width, or extra columns relative to the paired structured input.

    Subtract widths on each fold before taking medians. Fold-specific reductions or
    predictor differences otherwise turn a difference of medians into a false increment.
    """
    data = folds[folds.metric.astype(str).eq("columns.representation")]
    if data.empty:
        return pd.DataFrame(columns=["dataset_id", "representation", "columns"])
    data = data.astype({c: object for c in data.columns if isinstance(data[c].dtype, pd.CategoricalDtype)})
    data = data.assign(representation=[group_b.representation(r) for r in data.to_dict("records")])
    if incremental:
        keys = ["dataset_id", "model_id", "outer_fold"]
        keys += [k for k in ("split_id", "checkpoint_id", "pairing_identity", "n_train",
                             "training_size", "draw") if k in data and data[k].notna().any()]
        control = data.loc[data.representation.eq("baseline"), [*keys, "value"]].rename(
            columns={"value": "baseline_width"})
        if data.duplicated([*keys, "representation"]).any():
            raise ValueError("Duplicate predictor width for one dataset, fold and input")
        data = data.merge(control, on=keys, how="left", validate="many_to_one")
        if not np.isfinite(data.baseline_width).all():
            raise ValueError("Extra columns require a matching structured baseline width on every fold")
        data["value"] = data.value - data.baseline_width
    widths = data.groupby(["dataset_id", "representation"], as_index=False).value.median()
    widths = widths.rename(columns={"value": "columns"})
    medians = []
    for family in group_b.DECISION_FAMILIES:
        part = decision_rows(widths, family=family)
        if part.empty:
            continue
        part = part[part.provider.isin(roster)].copy()
        part["representation"] = family + "/" + part["mode"] + "/median"
        grouped = part.groupby(["dataset_id", "representation"], as_index=False).agg(
            columns=("columns", "median"), providers=("columns", "count"))
        medians.append(grouped[grouped.providers.eq(len(roster))].drop(columns="providers"))
    return pd.concat([widths, *medians], ignore_index=True)


def compactness(gains: pd.DataFrame, widths: pd.DataFrame, representations, *, outcome="raw_gain"):
    """Per dataset and input, pair its median gain over predictors with the supplied width."""
    data = gains[gains.representation.isin(representations)]
    if data.empty or widths.empty:
        return pd.DataFrame()
    out = _spread(data, ["dataset_id", "representation"], outcome)
    return out.merge(widths, on=["dataset_id", "representation"], how="inner")


def family_summaries(gains: pd.DataFrame, representations, *, n_boot=N_BOOT) -> pd.DataFrame:
    """Raw gain per task family (`summarize_by_family`) and the pooled headroom share
    (`summarize`, all datasets; ``task_family = "all"``), per predictor and arm."""
    data = gains[gains.representation.isin(representations)]
    if data.empty:
        return pd.DataFrame()
    by_family = group_b.summarize_by_family(data, n_boot=n_boot)
    pooled = group_b.summarize(data, n_boot=n_boot).assign(task_family="all")
    return pd.concat([by_family, pooled], ignore_index=True)


# --------------------------------------------------------------------------- B3


def headroom_table(medians: pd.DataFrame, *, representation="decision/both/median") -> pd.DataFrame:
    """Per dataset: the median model's raw gain and the baseline headroom (1 - baseline),
    median over predictors with ranges."""
    data = medians[medians.representation.eq(representation)].assign(
        headroom=lambda t: 1 - t.baseline)
    gain = _spread(data, ["dataset_id"], "raw_gain")
    room = _spread(data, ["dataset_id"], "headroom")[["dataset_id", "value", "low", "high"]]
    return gain.merge(room.rename(columns={"value": "headroom", "low": "headroom_low",
                                           "high": "headroom_high"}), on="dataset_id")


DIAGNOSTICS = ("standalone_classification_auc", "standalone_regression_spearman", "calibration_ece", "consensus_distance", "stability_excess_tv")


def _matched_model_panel(gains, roster, mode, outcome):
    """Use the same eligible datasets and predictors for cost and behavioural comparisons."""
    data = decision_rows(gains)
    predictors = _paper_predictors()
    datasets = set(text_column_counts())
    data = data[data["mode"].eq(mode) & data.provider.isin(roster)
                & data.dataset_id.isin(datasets) & data.model_id.isin(predictors)]
    if data.duplicated(["provider", "model_id", "dataset_id"]).any():
        raise ValueError("Several usefulness scores for one decision model, predictor and dataset")
    if outcome == "headroom_share":
        datasets -= set(group_b.near_ceiling_controls(data).dataset_id)
    data = data[data.dataset_id.isin(datasets) & np.isfinite(data[outcome])]
    complete = data.groupby("provider")[outcome].transform("count").eq(len(datasets) * len(predictors))
    return data[complete]


def model_usefulness_relations(gains: pd.DataFrame, diagnostics: pd.DataFrame, *, roster, mode="both",
                               outcome="headroom_share", n_permutations=None, seed=None):
    """Rank the models on common eligible datasets and compare with their Group A diagnostics."""
    if gains.empty or diagnostics is None or diagnostics.empty:
        return pd.DataFrame(), pd.DataFrame()
    data = _matched_model_panel(gains, roster, mode, outcome)
    if data.empty:
        return pd.DataFrame(), pd.DataFrame()
    per_predictor = data.groupby(["provider", "model_id"], as_index=False)[outcome].mean()
    usefulness = per_predictor.groupby("provider", as_index=False).agg(
        usefulness=(outcome, "mean"), low=(outcome, "min"), high=(outcome, "max"))
    usefulness["eligible_datasets"] = data.dataset_id.nunique()
    keep = ["provider", *[c for c in DIAGNOSTICS if c in diagnostics]]
    table = usefulness.merge(diagnostics[keep], on="provider", how="left")
    from decisionlift.api import load_yaml

    moderators = load_yaml("B6")["moderators"]
    n_permutations = moderators["n_permutations"] if n_permutations is None else n_permutations
    seed = moderators["seed"] if seed is None else seed
    relations = group_b.associations(
        table[["provider", "usefulness"]].assign(group="models").rename(columns={"provider": "unit"}),
        table[keep].rename(columns={"provider": "unit"}), by=("group",), unit="unit",
        outcome="usefulness", n_permutations=n_permutations, seed=seed, min_units=5)
    return table, relations


def column_refits(importance: pd.DataFrame, *, field_types: pd.DataFrame | None = None, roster=None) -> pd.DataFrame:
    """Per dataset x text column: median over decision models and predictors of the per-column
    arm minus its refit without that column (headline units; positive = the column helps)."""
    if importance is None or importance.empty:
        return pd.DataFrame()
    from decisionlift.evaluations.common.cohorts import decision_roster

    roster = decision_roster() if roster is None else roster
    importance = importance[importance.provider.isin(roster)]
    keys = ["dataset_id", "task_type", "text_column", "model_id"]
    if importance.duplicated([*keys, "provider"]).any():
        raise ValueError("Several refits for one column and decision model")
    per = importance.groupby(keys, as_index=False).agg(
        importance=("importance", "median"), providers=("importance", "count"))
    per = per[per.providers.eq(len(roster))]
    out = _spread(per, ["dataset_id", "text_column"], "importance")
    # A missing refit must never turn another field into the winner by default.
    # The median is unchanged. The counts explain when it hides disagreement.
    group = ["dataset_id", "model_id"]
    expected = importance.groupby("dataset_id").text_column.nunique()
    complete = per.groupby(group).text_column.transform("size").eq(per.dataset_id.map(expected))
    best = per.groupby(group).importance.rank(ascending=False, method="average").eq(1)
    votes = per.assign(complete=complete, first=complete & best & per.importance.gt(0))
    counts = votes.groupby(["dataset_id", "text_column"], as_index=False).agg(
        leading_predictors=("first", "sum"), compared_predictors=("complete", "sum"))
    out = out.merge(counts, on=["dataset_id", "text_column"], validate="one_to_one")
    if field_types is not None and not field_types.empty:
        types = field_types.assign(text_column=field_types.groupby("dataset_id").cumcount())
        out = out.merge(types[["dataset_id", "text_column", "field", "field_type"]],
                        on=["dataset_id", "text_column"], how="left")
    return out


#: Row cohorts for the B6 analysis of within-dataset gains.
COHORT_AXES = ("availability", "length", "baseline_entropy", "decision_confidence", "decision_agreement")


#: Decision feature sets with row cohorts and their phase: B1 views, decision + frozen (B2) and
#: decision + TAR (B3), the last two added 3 December 2026.
COHORT_FEATURES = ({fs: ("B1", "decision") for fs in group_b.MODE_LABELS}
                   | dict(group_b.COMBINED_FEATURE_SETS))


def row_cohort_cells(measured: pd.DataFrame, *, roster, headline_folds=None) -> pd.DataFrame:
    """Combine the declared models' row benefits per decision arm family, verifying their source
    arms at export (mean over the complete roster)."""
    import json

    keys = ["dataset", "task", "model", "features", "axis", "cohort"]
    columns = [*keys, "benefit", "decision_models", "family"]
    if measured.empty:
        return pd.DataFrame(columns=columns)
    phase = measured.features.map(lambda fs: COHORT_FEATURES.get(fs, (None,))[0])
    data = measured[measured.phase.eq(phase) & measured.axis.isin(COHORT_AXES)].copy()
    data["provider"] = data.representation.map(lambda rep: json.loads(rep)["provider"])
    data = data[data.provider.isin(roster)]
    if headline_folds is not None and not data.empty:
        names = {"dataset_id": "dataset", "task_type": "task", "model_id": "model", "checkpoint_id": "checkpoint",
                 "feature_set": "features", "recipe_id": "arm", "phase": "phase", "provider": "provider",
                 "split_id": "split_id", "data_identity": "data_identity"}
        source = headline_folds[[*names, "outer_fold"]].drop_duplicates()
        source = source.loc[source.outer_fold.isin(range(5))]
        complete = source.groupby(list(names), dropna=False, observed=True).outer_fold.transform("nunique").eq(5)
        expected = source.loc[complete, list(names)].rename(columns=names).drop_duplicates()
        observed = data[list(names.values())].drop_duplicates()
        checked = observed.merge(expected, how="left", indicator=True, validate="one_to_one")
        unmatched = checked[checked["_merge"].eq("left_only")]
        if not unmatched.empty:
            row = unmatched.iloc[0]
            raise ValueError(f"Row-benefit source differs from the benchmark folds for "
                             f"{row.dataset}/{row.model}/{row.provider}/{row.features}")
    if data.duplicated([*keys, "provider"]).any():
        raise ValueError("Several measurements for one row-benefit cohort and model")
    out = data.groupby(keys, as_index=False).agg(benefit=("benefit", "mean"), decision_models=("benefit", "count"))
    out["family"] = out.features.map(lambda fs: COHORT_FEATURES[fs][1])
    return out[out.decision_models.eq(len(roster))].reset_index(drop=True)[columns]


def cohort_benefits(cells: pd.DataFrame) -> pd.DataFrame:
    """Equal-dataset row benefit for each task family, over the prespecified paper predictors
    (B1 decision views; the decision + frozen and decision + TAR cells stay in the export)."""
    paper_models = _paper_predictors()

    if cells is None or cells.empty:
        return pd.DataFrame()
    data = cells[cells.model.isin(paper_models) & cells.axis.isin(COHORT_AXES)
                 & cells.features.isin(group_b.MODE_LABELS)].copy()
    data["task_family"] = data.task.map(group_b.task_family)
    data["mode"] = data.features.map(group_b.MODE_LABELS)
    keys = ["task_family", "mode", "axis", "cohort"]
    complete = data.groupby([*keys, "dataset"]).model.transform("nunique").eq(len(paper_models))
    per = data[complete].groupby([*keys, "model"], as_index=False).agg(
        benefit=("benefit", "mean"), datasets=("dataset", "nunique"))
    return per.groupby(keys, as_index=False).agg(
        mean_benefit=("benefit", "mean"), low=("benefit", "min"), high=("benefit", "max"),
        predictors=("model", "nunique"), datasets=("datasets", "first"))


def matched_row_extremes(cells: pd.DataFrame) -> pd.DataFrame:
    """Compare the two outer bands only within a common dataset and predictor.

    The export pools loss reductions over the full decision roster. It cannot
    evaluate a policy that skips the remaining rows at training or test time.
    """
    if cells is None or cells.empty:
        return pd.DataFrame()
    keep = cells[cells.features.eq("non_text_plus_both") & cells.model.isin(_paper_predictors())
                 & cells.axis.isin(["length", "baseline_entropy"])]
    keep = keep.rename(columns={"dataset": "dataset_id", "task": "task_type", "model": "model_id"})
    band = keep.cohort.astype(str).str.removeprefix("bin_").map({"0": "low", "3": "high"})
    keys = ["dataset_id", "task_type", "model_id", "axis"]
    pairs = keep.assign(band=band).dropna(subset=["band"]).pivot(index=keys, columns="band", values="benefit")
    pairs = pairs.reindex(columns=["low", "high"]).dropna().rename_axis(columns=None)
    pairs["high_minus_low"] = pairs.high - pairs.low
    return with_family(pairs.reset_index())


def length_reference(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compare text length with the mean on the same predictor’s other datasets."""
    if predictions is None or predictions.empty:
        return pd.DataFrame()
    rows = predictions.loc[predictions.input_set.eq("pre_extraction")].copy()
    if rows.duplicated(["model_id", "dataset_id"]).any() or not rows.outcome.eq("headroom_share").all():
        raise ValueError("Expected a single text-length forecast of headroom share per predictor and dataset")
    if not np.isfinite(rows[["actual", "predicted"]]).all(axis=None):
        raise ValueError("Text-length forecasts and targets must be finite")
    targets = rows.groupby("model_id").actual
    other_count = targets.transform("size") - 1
    rows["other_mean"] = (targets.transform("sum") - rows.actual) / other_count.where(other_count.gt(0))
    rows = rows.dropna(subset=["other_mean"])
    return rows.assign(length_error=(rows.predicted - rows.actual).abs(),
                        mean_error=(rows.other_mean - rows.actual).abs(),
                        positive=rows.actual.gt(0), recommended=rows.predicted.gt(0))


# --------------------------------------------------------------------------- B5


def size_draw_gains(head: pd.DataFrame, *, roster) -> pd.DataFrame:
    """Per dataset x predictor x arm x size x draw: five-fold mean gain over the same-size,
    same-draw baseline, plus the median decision model (median over the whole roster)."""
    from decisionlift.evaluations.common import data_efficiency

    per = data_efficiency.draw_gains(head)
    if per.empty:
        return per
    decision = per[per.representation.str.startswith("decision/")]
    parts = decision.representation.str.split("/")
    decision = decision[parts.str[2].isin(roster)].assign(mode=parts.str[1])
    median = decision.groupby(["dataset_id", "task_type", "model_id", "training_size", "draw", "mode"],
                              as_index=False).agg(raw_gain=("raw_gain", "median"),
                                                  headroom_share=("headroom_share", "median"),
                                                  baseline=("baseline", "first"), models=("representation", "nunique"))
    median = median[median.models.eq(len(set(roster)))]
    median["representation"] = "decision/" + median["mode"] + "/median"
    return pd.concat([per, median.drop(columns=["mode", "models"])], ignore_index=True)


def curve_predictors(receipt):
    """Use one common predictor panel for the whole grid during a withdrawal."""
    return tuple(m for m in _paper_predictors()
                 if not (receipt.get("withdrawn_linear_regression") and m == "linear"))


def size_curves(head: pd.DataFrame, *, roster, curves, representations, outcome="raw_gain",
                by_family=True, predictors=None, cfg=None):
    """B5 curves per task family: pooled gain over datasets per size (equal weights when draw
    variances are unavailable or zero, otherwise DerSimonian–Laird), for each
    predictor and for the mean over predictors (``model_id = "all"``: per dataset and draw the
    mean over the paper predictors, so its draw variance is that of the average). Each curve
    keeps one fixed dataset cohort (`data_efficiency.cohort_gains`). ``by_family=False`` pools
    every dataset of a curve (``task_family = "all"``); only the headroom share allows it."""
    return curves_from_draws(size_draw_gains(head, roster=roster), curves=curves, representations=representations,
                             outcome=outcome, by_family=by_family, predictors=predictors, cfg=cfg)


def curves_from_draws(per_draw, *, curves, representations, outcome="raw_gain",
                      by_family=True, predictors=None, cfg=None):
    """Reuse the matched draws when rendering several views of the same B5 export."""
    from decisionlift.evaluations.common import data_efficiency

    if per_draw.empty:
        return pd.DataFrame()
    per_draw = per_draw[per_draw.representation.isin(representations)]
    if per_draw.empty:
        return pd.DataFrame()
    paper_models = _paper_predictors() if predictors is None else predictors

    per_draw = per_draw[per_draw.model_id.isin(paper_models)]
    counts = per_draw.groupby(["dataset_id", "representation", "training_size", "draw"]).model_id.transform("nunique")
    valid_share = per_draw.groupby(["dataset_id", "representation", "training_size", "draw"]).headroom_share.transform("count")
    per_draw = per_draw.assign(complete_share=valid_share.eq(len(paper_models)))
    averaged = (per_draw[counts.eq(len(paper_models))]
                .groupby(["dataset_id", "task_type", "representation", "training_size", "draw"], as_index=False)
                [["raw_gain", "headroom_share", "baseline", "complete_share"]].mean().assign(model_id="all"))
    averaged.loc[~averaged.complete_share.astype(bool), "headroom_share"] = np.nan
    sizes = data_efficiency.over_draws(pd.concat([per_draw, averaged], ignore_index=True), cfg=cfg)
    cohorts = data_efficiency.cohort_gains(sizes, curves)
    if not by_family:
        if outcome == "raw_gain":
            raise ValueError("Raw AUC and R^2 gains are never pooled across task families")
        pooled = data_efficiency.pooled_curve(cohorts, outcome=outcome)
        return pooled.assign(task_family="all") if not pooled.empty else pooled
    parts = []
    for family, group in with_family(cohorts).groupby("task_family"):
        pooled = data_efficiency.pooled_curve(group.drop(columns="task_family"), outcome=outcome)
        parts.append(pooled.assign(task_family=family))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def slopes_from_draws(per_draw, *, representations, max_size=2048, outcome="raw_gain", cfg=None, predictors=None):
    """Fit slopes using the same matched score reductions as the B5 curves."""
    from decisionlift.evaluations.common import data_efficiency

    if per_draw.empty:
        return pd.DataFrame()
    per_draw = per_draw[per_draw.representation.isin(representations) & per_draw.training_size.le(max_size)]
    if per_draw.empty:
        return pd.DataFrame()
    cfg = cfg or data_efficiency.config()
    sizes = data_efficiency.over_draws(per_draw, cfg=cfg)
    required = [s for s in cfg["curves"]["main"]["sizes"] if s <= max_size]
    by = ["dataset_id", "model_id", "representation"]
    sizes = sizes[sizes.training_size.isin(required)]
    sizes = sizes[sizes.groupby(by).training_size.transform("nunique").eq(len(required))]
    slopes = data_efficiency.gain_slopes(sizes, outcome=outcome, planned=required)
    slopes = slopes[slopes.complete] if not slopes.empty else slopes
    if slopes.empty:
        return pd.DataFrame()
    paper_models = _paper_predictors() if predictors is None else predictors

    slopes = slopes[slopes.model_id.isin(paper_models)]
    complete = slopes.groupby(["dataset_id", "representation"]).model_id.transform("nunique").eq(len(paper_models))
    return _spread(slopes[complete], ["dataset_id", "representation"], "slope_per_doubling")


# --------------------------------------------------------------------------- B4


def native_answer_increments(gains: pd.DataFrame | None, *, roster) -> pd.DataFrame:
    """Median paired change for a complete roster on one native system and dataset."""
    if gains is None or gains.empty:
        return pd.DataFrame()
    keys = ["dataset_id", "model_id"]
    panel = gains[gains.provider.isin(roster)].copy()
    if panel.groupby("dataset_id", observed=True).task_type.nunique().gt(1).any():
        raise ValueError("Native systems disagree on the task type")
    if panel.duplicated([*keys, "provider"]).any():
        raise ValueError("Duplicate native comparison for a decision model and task")
    panel = panel[np.isfinite(panel[["baseline", "score", "gain"]]).all(axis=1)]
    if not np.allclose(panel.score - panel.baseline, panel.gain, rtol=0, atol=1e-12):
        raise ValueError("Native score and paired gain disagree")
    by_system = panel.groupby(keys, observed=True)
    if by_system.baseline.nunique().gt(1).any():
        raise ValueError("Native scores disagree on the baseline within a dataset and system")
    stats = by_system.agg(task_type=("task_type", "first"), native=("baseline", "first"), with_answers=("score", "median"),
                          increment=("gain", "median"), models=("provider", "nunique"))
    stats = stats[stats.models.eq(len(roster))].reset_index()
    if stats.empty:
        return stats
    return with_family(stats)


NATIVE_REFERENCES = ("baseline", "decision/both/median", "tar/e5_small_v2_tar/per_column32",
                     "decision+tar/both/median")


def native_scores(head: pd.DataFrame, *, roster) -> pd.DataFrame:
    """Compare native systems with tabular scores, taking fold means before roster medians."""
    if head.empty:
        return pd.DataFrame()
    group_b.validate_fold_identities(head)
    if head.groupby("dataset_id").task_type.nunique().gt(1).any():
        raise ValueError("Native systems and tabular predictors disagree on the task type")
    predictors = _paper_predictors()
    native = _complete_headline_means(head[head.representation.str.startswith("native/")])
    tabular = head[head.model_id.isin(predictors)]
    paired = group_b.dataset_gains(group_b.fold_gains(tabular))
    summaries = group_b.median_over_decision_models(paired, roster=roster)
    _, answers, tuned, combined = NATIVE_REFERENCES
    panel = summaries[summaries.representation.isin([answers, combined])].copy()
    panel["value"] = panel.baseline + panel.raw_gain
    panel["folds"] = 5
    # Pair all tabular references on the four predictors, even if an export is partial.
    complete = panel.groupby(["dataset_id", "representation"]).model_id.transform("size").eq(len(predictors))
    panel = panel[complete]
    baseline = panel[panel.representation.eq(answers)].copy()
    baseline["value"] = baseline.baseline
    baseline["representation"] = "baseline"
    panel = panel[panel.dataset_id.isin(baseline.dataset_id)]
    context = paired[paired.representation.eq(tuned) & paired.dataset_id.isin(baseline.dataset_id)].copy()
    context = context[context.groupby("dataset_id").model_id.transform("size").eq(len(predictors))]
    context["value"] = context.augmented
    references = (baseline, context, panel)
    return with_family(pd.concat([native, *(part[native.columns] for part in references)], ignore_index=True))


def native_reference_counts(scores: pd.DataFrame, *, systems=None) -> pd.DataFrame:
    """Compare reference means with every named native system on the same complete datasets."""
    references = list(NATIVE_REFERENCES)
    if systems is None:
        systems = [f"native/{name}" for name in _paper_predictors("B4")]
    systems = list(dict.fromkeys(systems))
    if scores.empty or not systems:
        return pd.DataFrame()
    native = scores[scores.representation.isin(systems)].pivot(
        index="dataset_id", columns="representation", values="value").reindex(columns=systems)
    panel = scores[scores.representation.isin(references)]
    tabular = panel.groupby(["dataset_id", "representation"]).value.mean().unstack()
    common = tabular.reindex(columns=references).join(native, how="inner").dropna()
    if common.empty:
        return pd.DataFrame()
    best = common[systems].max(axis=1)
    counts = {f"ahead by > {margin:g}": common[references].gt(best + margin, axis=0).sum()
              for margin in (0, .001, .01)}
    return pd.DataFrame({"datasets": len(common), **counts})


# --------------------------------------------------------------------- B synthesis


LADDER = (
    "structured",
    "decision/per_column/median", "decision/joint/median", "decision/both/median",
    "decision+frozen/both/median", "decision+tar/both/median",
    "frozen/e5_small_v2/per_column32", "frozen/e5_small_v2/joint64",
    "frozen/e5_large_v2/per_column32", "frozen/e5_large_v2/joint64",
    "frozen/qwen3_embedding_0_6b/per_column32", "frozen/qwen3_embedding_0_6b/joint64",
    "probe/e5_small_v2/per_column", "probe/e5_small_v2/joint",
    "probe/e5_large_v2/per_column", "probe/e5_large_v2/joint",
    "probe/qwen3_embedding_0_6b/per_column", "probe/qwen3_embedding_0_6b/joint",
    "tar/e5_small_v2_tar/per_column32", "tar/e5_small_v2_tar/joint64",
)


def _complete_headline_means(head: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset_id", "task_type", "model_id", "representation"]
    if head.duplicated([*keys, "outer_fold"]).any():
        raise ValueError("Duplicate headline fold for a native system or its baseline")
    per = head.assign(value=head.value.where(np.isfinite(head.value))).groupby(keys, as_index=False).agg(
        value=("value", "mean"), folds=("value", "count"))
    return per[per.folds.eq(5)]


def native_gains(head: pd.DataFrame) -> pd.DataFrame:
    """Native system minus the median no-text baseline over the paper predictors, per dataset
    (native systems share no predictor; ``model_id = "native"``)."""
    paper_models = _paper_predictors()

    group_b.validate_fold_identities(head)
    per = _complete_headline_means(head)
    candidates = per[per.representation.eq("baseline") & per.model_id.isin(paper_models)]
    base = candidates.groupby("dataset_id").value.agg(["median", "count"])
    base = base.loc[base["count"].eq(len(paper_models)), "median"].rename("baseline")
    native = per[per.representation.str.startswith("native/")].merge(base.reset_index(), on="dataset_id")
    if native.empty:
        return pd.DataFrame()
    native = native.assign(raw_gain=native.value - native.baseline, model_id="native")
    from decisionlift.results.metrics import headroom_share

    native["headroom_share"] = headroom_share(native.baseline + native.raw_gain, native.baseline)
    native["family"] = "native"
    return native.drop(columns=["value", "folds"])


def representations(*exports: dict) -> dict:
    """One frame set from the B2 and B3 exports (alternatives to decision features).

    Both exports carry the B1 control arms; identical rows appear once."""
    present = [e for e in exports if e]
    if not present:
        return {}
    combined = {}
    for name in dict.fromkeys(k for e in present for k in e):
        parts = [e[name] for e in present if isinstance(e.get(name), pd.DataFrame) and not e[name].empty]
        if parts:
            columns = list(dict.fromkeys(column for part in parts for column in part.columns))
            # Some recorded quantities only apply to one representation. Infer their
            # dtype from observed values, and retain even wholly unmeasured columns.
            data = pd.concat([p.dropna(axis=1, how="all") for p in parts], ignore_index=True)
            combined[name] = data.reindex(columns=columns).drop_duplicates().reset_index(drop=True)
        else:
            combined[name] = next(e[name] for e in present if name in e)
    return combined


def ladder_gains(b1: dict, b2: dict, b4: dict) -> pd.DataFrame:
    """Per dataset x predictor x arm gains behind the ladder: the B1 median-model rows, every
    combined B2/B3 arm (`representations`) and each native system against the median no-text
    baseline (`native_gains`, ``model_id = "native"``). Overlapping exports must agree."""
    parts = []
    if b1:
        parts.append(b1["median_gains"])
        if "dataset_gains" in b1:  # structured_only is provider-independent (per predictor)
            parts.append(b1["dataset_gains"][b1["dataset_gains"].family.eq("structured")])
    if b2:
        parts += [b2["dataset_gains"], b2["median_gains"]]
    if b4:
        parts.append(native_gains(group_b.headline(b4["folds"])))
    parts = [p for p in parts if p is not None and not p.empty]
    if not parts:
        return pd.DataFrame()
    merged_heads(*((frames or {}).get("folds") for frames in (b1, b2, b4)))
    gains = pd.concat(parts, ignore_index=True)
    keys = ["dataset_id", "task_type", "model_id", "representation"]
    gains = gains[[*keys, "raw_gain", "headroom_share", "baseline", "family"]].drop_duplicates()
    if gains.duplicated(keys).any():
        raise ValueError("Overlapping exports disagree on a representation gain")
    return gains.reset_index(drop=True)


def _ladder_arms(representations, published_order):
    extra = {name for name in representations if isinstance(name, str)
             and name.startswith(("frozen/", "probe/", "tar/", "native/"))}
    return [*published_order, *sorted(extra.difference(published_order))]


def ladder(b1: dict, b2: dict, b4: dict, *, n_boot=N_BOOT) -> pd.DataFrame:
    """Every main arm's per-family raw gain and pooled headroom share (`family_summaries`),
    from the B1, the combined B2/B3 (`representations`) and B4 exports that exist."""
    gains = ladder_gains(b1, b2, b4)
    if gains.empty:
        return pd.DataFrame()
    arms = _ladder_arms(gains.representation, LADDER)
    return family_summaries(gains, arms, n_boot=n_boot)


#: The synthesis's headline rungs, in reading order: decision views, combined, frozen encoders
#: (the matched per-column PCA32 recipe), label-trained (classifier on E5-small, TAR), then the
#: native-text systems that exist. Joint-recipe variants stay in the full ladder.
HEADLINE_ARMS = ("decision/per_column/median", "decision/joint/median", "decision/both/median",
                 "decision+frozen/both/median", "decision+tar/both/median",
                 "frozen/e5_small_v2/per_column32",
                 "frozen/e5_large_v2/per_column32", "frozen/qwen3_embedding_0_6b/per_column32",
                 "probe/e5_small_v2/per_column", "tar/e5_small_v2_tar/per_column32")


def headline_arms(present) -> list[str]:
    present = set(present)
    return [a for a in HEADLINE_ARMS if a in present] + sorted(a for a in present if str(a).startswith("native/"))


def dataset_arm_matrix(gains: pd.DataFrame, arms, *, outcome="headroom_share") -> pd.DataFrame:
    """Use complete predictor panels. A perfect baseline leaves no gap to close."""
    predictors = _paper_predictors()
    native = gains.representation.str.startswith("native/")
    data = gains[gains.representation.isin(arms) & (native | gains.model_id.isin(predictors))].copy()
    if data.empty:
        return pd.DataFrame()
    keys = ["dataset_id", "representation"]
    if data.duplicated([*keys, "model_id"]).any():
        raise ValueError("A heatmap cell contains repeated predictors")
    eligible = np.isfinite(data[outcome])
    ceiling = ((data.baseline == 1) & np.isfinite(data.baseline) & np.isfinite(data.raw_gain)
               if outcome == "headroom_share" else False)
    data["at_ceiling"] = ~eligible & ceiling
    data[outcome] = data[outcome].where(eligible)
    table = _spread(data, keys, outcome).drop(columns="predictors")
    counts = data.groupby(keys, as_index=False).agg(predictors=(outcome, "count"), at_ceiling=("at_ceiling", "sum"))
    table = table.merge(counts, on=keys, validate="1:1")
    expected = np.where(table.representation.str.startswith("native/"), 1, len(predictors))
    table["missing"] = expected - table.predictors - table.at_ceiling
    table.loc[table.missing.ne(0), ["value", "low", "high"]] = np.nan
    return table


def wtl_over_predictors(gains: pd.DataFrame, arms, *, tie=group_b.TIE_TOLERANCE) -> pd.DataFrame:
    """Dataset-level win/tie/loss counts against the same predictor's no-text baseline, per arm
    and predictor, plus ``model_id = "median"``: the per-dataset median raw gain over the
    predictors (natives keep their one comparison). Raw gains decide only the sign, with the
    fixed 0.001 tie band, so AUC and R^2 datasets can be counted together."""
    data = gains[gains.representation.isin(arms)]
    if data.empty:
        return pd.DataFrame()
    per = data[["dataset_id", "model_id", "representation", "raw_gain"]]
    predictors = _paper_predictors()
    cells = per[per.model_id.isin(predictors) & np.isfinite(per.raw_gain)]
    if cells.duplicated(["dataset_id", "representation", "model_id"]).any():
        raise ValueError("A predictor can contribute only once to a dataset median")
    median = cells.groupby(["dataset_id", "representation"], as_index=False, observed=True).agg(
        raw_gain=("raw_gain", "median"), predictors=("model_id", "nunique"))
    median = median[median.predictors.eq(len(predictors))].drop(columns="predictors").assign(model_id="median")
    native = per[per.model_id.eq("native")].assign(model_id="median")
    rows = []
    per = per[per.model_id.ne("native")]
    for (model, arm), group in pd.concat([per, median, native], ignore_index=True).groupby(
            ["model_id", "representation"]):
        raw = group.raw_gain.to_numpy(float)
        raw = raw[np.isfinite(raw)]
        rows.append({"model_id": model, "representation": arm, "datasets": len(raw),
                     "wins": int((raw > tie).sum()), "ties": int((np.abs(raw) <= tie).sum()),
                     "losses": int((raw < -tie).sum())})
    return pd.DataFrame(rows)


def arm_rank_stability(summary: pd.DataFrame, arms, *, value="mean_headroom_share"):
    """Rank of every arm within each predictor by its pooled equal-dataset value (1 = best) and
    Kendall tau_b between every pair of predictors' arm orderings (`analysis.yaml`
    ranking_stability). Native systems share no predictor and are left out. Returns
    ``(ranks, tau)``."""
    from scipy.stats import kendalltau

    paper_models = _paper_predictors()

    data = summary[summary.representation.isin(arms) & summary.model_id.isin(paper_models)]
    if "task_family" in data:
        data = data[data.task_family.eq("all")]
    table = data.pivot_table(index="representation", columns="model_id", values=value).dropna()
    if table.empty or table.shape[1] < 2:
        return pd.DataFrame(), pd.DataFrame()
    ranks = table.rank(ascending=False, method="average")
    long = ranks.stack().rename("rank").reset_index().merge(
        table.stack().rename(value).reset_index(), on=["representation", "model_id"])
    rows = []
    models = list(table.columns)
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            rows.append({"predictor_a": a, "predictor_b": b, "arms": len(table),
                         "tau_b": float(kendalltau(table[a], table[b]).statistic)})
    return long, pd.DataFrame(rows)


def dataset_shares(medians: pd.DataFrame, properties: pd.DataFrame | None = None, *,
                   representation="decision/both/median") -> pd.DataFrame:
    """Per dataset: the median model's headroom share (median over predictors, with range),
    joined to the label-free B6 properties when given."""
    data = medians[medians.representation.eq(representation)]
    if data.empty:
        return pd.DataFrame()
    out = _spread(data, ["dataset_id"], "headroom_share")
    if properties is not None and not properties.empty:
        out = out.merge(properties.drop(columns=[c for c in ("task_type",) if c in properties]),
                        on="dataset_id", how="left")
    return out


MAIN_ARMS = ("baseline", "structured", "decision/both/median", "decision+frozen/both/median",
             "decision+tar/both/median", "frozen/e5_small_v2/per_column32",
             "probe/e5_small_v2/per_column", "tar/e5_small_v2_tar/per_column32")


def main_arm_fold_scores(b1: dict, b2: dict, *, roster) -> pd.DataFrame:
    """Fold scores of the main arms (median decision models at the fold level)."""
    head = merged_heads(*((frames or {}).get("folds") for frames in (b1, b2)))
    if head.empty:
        return head
    medians = [median_fold_scores(head, roster=roster, modes=("both",), family=family)
               for family in group_b.DECISION_FAMILIES]
    head = pd.concat([head, *medians], ignore_index=True)
    return head[head.representation.isin(MAIN_ARMS)]


# ------------------------------------------------- normalised score (MulTaBench-style)

#: Arms of the B synthesis normalised-score ladder: the no-text baseline, then the ladder.
NORMALIZED_LADDER = ("baseline", *LADDER)
FOLD_KEYS = ["dataset_id", "task_type", "model_id", "representation", "outer_fold"]


def merged_heads(*folds_tables) -> pd.DataFrame:
    """Union of headline cells; overlapping exports must agree on score, split, checkpoint and recipe."""
    keys = [*FOLD_KEYS, "checkpoint_id", "split_id", "value"]
    parts = []
    for folds in folds_tables:
        if folds is None or folds.empty:
            continue
        head = group_b.headline(folds)
        parts.append(head[[*keys, *(c for c in ("recipe_id", "pairing_identity") if c in head)]])
    if not parts:
        return pd.DataFrame(columns=keys)
    merged = pd.concat(parts, ignore_index=True).drop_duplicates()
    if merged.duplicated(FOLD_KEYS).any():
        raise ValueError("Overlapping exports disagree on the identity or value of a headline fold")
    group_b.validate_fold_identities(merged)
    return merged[[*keys, *(["pairing_identity"] if "pairing_identity" in merged else [])]]


def normalized_view(head: pd.DataFrame, representations, *, roster, n_boot=N_BOOT, seed=SEED):
    """MulTaBench-style normalised score of the given arms over every predictor present.

    Configurations are (predictor, arm); per dataset and outer fold the headline score is min-max
    normalised across ALL of them (`group_b.normalized_scores`: negative R^2 clipped at 0, tied or
    incomplete cells excluded), averaged over folds, then summarised over datasets with equal
    weight (`group_b.summarize_normalized`, dataset bootstrap). Median-model arms use the per-fold
    median over the whole roster (`median_fold_scores`). Returns ``(per_dataset, summary)``; both
    empty when no arm is present. The scores are relative to this comparison set.
    """
    if head is None or head.empty:
        return pd.DataFrame(), pd.DataFrame()
    wanted = list(dict.fromkeys(representations))
    medians = []
    for family in group_b.DECISION_FAMILIES:
        modes = [r.removeprefix(f"{family}/").removesuffix("/median") for r in wanted
                 if r.startswith(f"{family}/") and r.endswith("/median")]
        if modes:
            medians.append(median_fold_scores(head, roster=roster, modes=tuple(modes), family=family))
    fold = pd.concat([head, *medians], ignore_index=True)
    fold = fold[fold.representation.isin(wanted)]
    group_b.validate_fold_identities(fold)
    if fold.empty:
        return pd.DataFrame(), pd.DataFrame()
    per_dataset = group_b.normalized_scores(fold)
    return per_dataset, group_b.summarize_normalized(per_dataset, n_boot=n_boot, seed=seed)


def compute_costs(folds: pd.DataFrame, *, rows: dict | None = None, extraction: pd.DataFrame | None = None,
                  roster=()) -> pd.DataFrame:
    """Report predictor fit time per training row and extraction GPU time per audited request.

    Exact training counts come from the fit record. One row can generate several requests,
    and identical inputs across rows share an answer. The two rates have different denominators.
    """
    fit = folds[folds.metric.astype(str).eq("seconds.fit")]
    if fit.empty:
        return pd.DataFrame()
    fit = fit.astype({c: object for c in fit.columns if isinstance(fit[c].dtype, pd.CategoricalDtype)})
    fit = fit.assign(representation=[group_b.representation(r) for r in fit.to_dict("records")])
    training = pd.to_numeric(fit.get("n_train", pd.Series(np.nan, index=fit.index)))
    if rows is not None:
        # Legacy B1 exports use all rows and five balanced outer folds. The first N%5
        # folds contain one extra test row. Use an exact count supplied by the caller.
        n = fit.dataset_id.map(rows).astype(float)
        training = training.fillna((n - n // 5 - fit.outer_fold.lt(n % 5)).where(fit.phase.eq("B1")))
    fit = fit.assign(hours_per_1000=fit.value.astype(float) / training.where(training.gt(0)) * 1000 / 3600)
    out = fit.groupby("representation", as_index=False).hours_per_1000.median().rename(
        columns={"hours_per_1000": "fit_hours_per_1000_rows"})
    cost = "gpu_hours_per_1000_requests"
    out[cost] = np.nan
    if extraction is not None and not extraction.empty:
        lookup = extraction.set_index("provider").gpu_hours_per_1000_requests
        provider = out.representation.str.rsplit("/", n=1).str[-1]
        # The ledger covers the combined per-column and joint workload for each provider.
        decision = out.representation.str.startswith("decision/both/")
        out.loc[decision, cost] = provider[decision].map(lookup).to_numpy()
    medians = []
    for family in group_b.DECISION_FAMILIES:
        part = decision_rows(out, family=family)
        part = part[part.provider.isin(roster)].copy()
        if part.empty:
            continue
        part["representation"] = family + "/" + part["mode"] + "/median"
        part = part.drop(columns=["mode", "provider"])
        groups = part.groupby("representation")
        medians.append(groups.median(numeric_only=True).where(groups.count().eq(len(roster))).reset_index())
    return pd.concat([out, *medians], ignore_index=True)


def quality_cost_panel(ladder, b1, alternatives, native, *, extraction, roster):
    """Use dataset pairs even for exports predating explicit ceiling counts."""
    fit_rows = []
    for export in (b1, alternatives, native):
        if export:
            folds = export["folds"]
            fit_rows.append(folds.loc[folds.metric.eq("seconds.fit")].dropna(how="all", axis=1))
    costs = compute_costs(pd.concat(fit_rows, ignore_index=True), extraction=extraction, roster=roster)
    gains = b1["dataset_gains"]
    both = gains.loc[gains.representation.str.startswith("decision/both/")]
    single = group_b.summarize(both)
    points = pareto_points([ladder, single], costs)
    if points.empty:
        return points
    # The published B1 score takes the predictor mean per eligible dataset.
    # Do not silently substitute the descriptive median used for comparing input types.
    matched = _matched_model_panel(gains, roster, "both", "headroom_share")
    averages = matched.groupby(["representation", "dataset_id"]).headroom_share.mean()
    individual = points.representation.str.startswith("decision/both/") & ~points.representation.str.endswith("/median")
    points["utility"] = np.nan
    points["eligible_datasets"] = np.nan
    for arm, values in averages.groupby(level="representation"):
        mask = points.representation.eq(arm)
        points.loc[mask, "utility"] = float(values.mean())
        points.loc[mask, "eligible_datasets"] = len(values)
    missing = individual & points.utility.isna()
    points.attrs["excluded_arms"] = sorted(set(points.attrs["excluded_arms"]) | set(points.loc[missing, "representation"]))
    return points.loc[~missing].copy()


def pareto_points(summaries, costs: pd.DataFrame) -> pd.DataFrame:
    """Per arm: mean headroom share (median over predictors, with range) beside its compute cost.

    `summaries`: `ladder` output and/or a `group_b.summarize` table (single decision models);
    only pooled (all-dataset) rows are used.
    """
    frames = [s for s in summaries if s is not None and not s.empty]
    if not frames or costs is None or costs.empty:
        return pd.DataFrame()
    pooled = pd.concat([f[f.task_family.eq("all")] if "task_family" in f else f for f in frames],
                       ignore_index=True).drop_duplicates(["model_id", "representation"])
    candidate_arms = set(pooled.representation)
    # Restrict the comparison to a shared suite and every planned predictor.
    expected = len(dataset_rows())
    if "datasets" in pooled:
        pooled = pooled[pooled.datasets.eq(expected)]
    if "headroom_datasets" in pooled:
        # A perfect control still needs all paired observations. Never
        # interpret a missing fit as a planned exclusion in a legacy table.
        eligible = pooled.get("eligible_headroom_datasets", pd.Series(expected, index=pooled.index)).fillna(expected)
        pooled = pooled[pooled.headroom_datasets.eq(eligible) & eligible.gt(0)]
    if "raw_gain_datasets" in pooled:
        pooled = pooled[pooled.raw_gain_datasets.eq(expected)]
    pooled = pooled[np.isfinite(pooled.mean_headroom_share)]
    predictors = set(_paper_predictors())
    allowed = pooled.groupby("representation", observed=True).model_id.agg(lambda x: set(x))
    complete = {name for name, models in allowed.items() if models == predictors or models == {"native"}}
    pooled = pooled[pooled.representation.isin(complete)]
    points = pooled.groupby("representation", as_index=False).agg(
        value=("mean_headroom_share", "median"), low=("mean_headroom_share", "min"),
        high=("mean_headroom_share", "max"))
    result = points.merge(costs, on="representation", how="left")
    result.attrs["excluded_arms"] = sorted(candidate_arms - set(result.representation))
    return result


def normalized_ladder(b1: dict, b2: dict, b4: dict, *, roster, n_boot=N_BOOT):
    """The B synthesis ladder (no-text baseline, every main arm, each native system) on the
    normalised score, from the B1, combined B2/B3 and B4 fold tables that exist (B1 arms first;
    `merged_heads`). Returns ``(per_dataset, summary)``; relative to this set."""
    head = merged_heads(*((f or {}).get("folds") for f in (b1, b2, b4)))
    return normalized_view(head, _ladder_arms(head.representation, NORMALIZED_LADDER), roster=roster, n_boot=n_boot)
