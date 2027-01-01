"""Descriptive B5 comparisons on observed budgets. No fitted or interpolated curves."""

from __future__ import annotations

import numpy as np
import pandas as pd

from decisionlift.evaluations.common.data_efficiency import over_draws, planned_sizes
from decisionlift.evaluations.common.gains import TIE_TOLERANCE
from study.group_b_views import size_draw_gains

ANSWERS = "decision/both/median"
REFERENCE = "frozen/e5_small_v2/per_column32"  # The default control in every figure.
CONTROLS = {
    "frozen/e5_small_v2/per_column32": "Frozen E5-small",
    "probe/e5_small_v2/per_column": "Probe on E5-small",
}


def regression_tail(folds):
    """Flag errors above 10 held-out target SDs using RMSE / population SD = sqrt(1 - R²)."""
    reg = folds.loc[folds.metric.eq("r2") & folds.value.notna()]
    flagged = reg.value.lt(1 - 10 ** 2)
    keys = ["model_id", "dataset_id", "feature_set", "training_size"]
    groups = reg.assign(flagged=flagged).groupby(keys, observed=True, as_index=False).agg(
        fits=("value", "size"), flagged=("flagged", "sum"), median_r2=("value", "median"),
        minimum_r2=("value", "min"),
    )
    return groups.loc[groups.flagged.gt(0)], reg.loc[flagged]


def classification_tail(folds):
    """Describe large held-out log losses without dropping fits or changing the AUC estimand."""
    scores = folds[folds.metric.eq("log_loss") & folds.value.notna()]
    keys = ["model_id", "dataset_id", "feature_set", "training_size"]
    groups = scores.assign(flagged=scores.value.gt(5)).groupby(keys, observed=True, as_index=False).agg(
        fits=("value", "size"), flagged=("flagged", "sum"), median_loss=("value", "median"),
        maximum_loss=("value", "max"),
    )
    return groups[groups.flagged.gt(0)]


def _sustained(condition):
    """First index from which the comparison holds through the last tested size."""
    hits = np.flatnonzero(np.logical_and.accumulate(condition[::-1])[::-1])
    return int(hits[0]) if len(hits) else None


def compare_budgets(answer, control, sizes):
    """Compare two complete matched series in their original score units."""
    a, b = np.asarray(answer, dtype=float), np.asarray(control, dtype=float)
    n = np.asarray(sizes, dtype=float)
    if (n.ndim != 1 or len(n) < 2 or a.shape != n.shape or b.shape != n.shape
            or not np.isfinite([a, b, n]).all() or np.any(n < 1)
            or np.any(n != np.floor(n)) or np.any(np.diff(n) <= 0)):
        raise ValueError("Expected complete score series at strictly increasing labelled budgets")
    n = n.astype(int)
    # A matched target can be sustained from the smallest size. This is a grid
    # estimate only. A transient crossing followed by a reversal does not qualify.
    reach = _sustained(a >= b[-1] - TIE_TOLERANCE)
    reference = _sustained(b >= b[-1] - TIE_TOLERANCE)
    catch = _sustained(b >= a - TIE_TOLERANCE)
    if catch is None:
        status = "Answers ahead at last budget"
    elif catch == 0:
        status = "Control never behind"
    else:
        status = "Control caught up"
    return dict(first_budget=n[0], target_budget=n[-1], target_score=b[-1],
                answer_budget=n[reach] if reach is not None else np.nan,
                control_budget=n[reference], label_saving=1 - n[reach] / n[reference] if reach is not None else np.nan,
                crossover_budget=n[catch] if status == "Control caught up" else np.nan,
                crossover_status=status, first_gap=a[0] - b[0], last_gap=a[-1] - b[-1])


def budget_comparisons(head, *, roster, cfg):
    """One equally weighted comparison per dataset, predictor and control.

    Average matched-fold scores within each draw and take the complete-roster
    median for answers before averaging over the complete planned draws.
    """
    return requirements_from_draws(size_draw_gains(head, roster=roster), head=head, cfg=cfg)


def _mean_scores(per, cfg):
    """Compute each score only after all planned draws are present."""
    if per.empty:
        return pd.DataFrame()
    grid = cfg["curves"]["main"]["sizes"]
    per = per[per.training_size.isin(grid) & per.representation.isin([ANSWERS, *CONTROLS])]
    if per.empty:
        return pd.DataFrame()
    means = over_draws(per, cfg)
    means["score"] = means.baseline + means.raw_gain
    return means


def requirements_from_draws(per, *, head, cfg):
    """Preserve missing comparisons for the complete original predictor list."""
    means = _mean_scores(per, cfg)
    if means.empty:
        return pd.DataFrame()
    grid = cfg["curves"]["main"]["sizes"]
    out = []
    groups = means.groupby(["dataset_id", "task_type", "model_id"], observed=True)
    for dataset, task, model in head[["dataset_id", "task_type"]].drop_duplicates().merge(
            head[["model_id"]].drop_duplicates(), how="cross").itertuples(index=False, name=None):
        rows = means.iloc[groups.indices.get((dataset, task, model), [])]
        scores = rows.pivot(index="training_size", columns="representation", values="score").reindex(grid)
        for arm, name in CONTROLS.items():
            pair = scores.reindex(columns=[ANSWERS, arm])
            complete = np.isfinite(pair.to_numpy()).all()
            stats = compare_budgets(pair[ANSWERS], pair[arm], grid) if complete else {}
            out.append(dict(dataset_id=dataset, task_type=task, model_id=model, control=name,
                            complete=complete, **stats))
    return pd.DataFrame(out)


def matched_advantage(per, *, predictors, cfg):
    """Direct differences at common sizes. Never subtract independently weighted curves."""
    from study.group_b_views import with_family

    means = _mean_scores(per, cfg)
    if means.empty:
        return pd.DataFrame()
    grid = cfg["curves"]["main"]["sizes"]
    tasks = per[["dataset_id", "task_type"]].drop_duplicates()
    if tasks.dataset_id.duplicated().any() or not predictors or len(set(predictors)) != len(predictors):
        raise ValueError("B5 requires one task type per dataset and distinct predictors")
    keys = ["dataset_id", "task_type", "model_id", "training_size"]
    want = (tasks.merge(pd.DataFrame({"model_id": list(predictors)}), how="cross")
            .merge(pd.DataFrame({"training_size": grid}), how="cross"))
    scores = means.pivot(index=keys, columns="representation", values="score").reindex(
        index=pd.MultiIndex.from_frame(want), columns=[ANSWERS, *CONTROLS])
    if not np.isfinite(scores.to_numpy()).all():
        # A partial export may still support the individual attainment table.
        return pd.DataFrame()
    gaps = scores[ANSWERS].to_numpy()[:, None] - scores[list(CONTROLS)].to_numpy()
    pairs = pd.DataFrame(gaps, index=scores.index, columns=list(CONTROLS))
    by_task = pairs.groupby(level=["dataset_id", "task_type", "training_size"]).mean().reset_index()
    return with_family(by_task.melt(id_vars=["dataset_id", "task_type", "training_size"],
                                    var_name="control", value_name="advantage"))


def predictor_sensitivity(per, full, *, predictors, cfg):
    """Repeat each complete comparison without the linear arm, keeping task families separate."""
    others = tuple(model for model in predictors if model != "linear")
    if len(others) == len(predictors) or not others or full.empty:
        return pd.DataFrame()
    reduced = matched_advantage(per, predictors=others, cfg=cfg)
    if reduced.empty:
        return pd.DataFrame()
    keys = ["dataset_id", "task_family", "training_size", "control"]
    paired = full.merge(reduced, on=keys, suffixes=("", "_without_linear"), validate="1:1", how="outer")
    if paired[["advantage", "advantage_without_linear"]].isna().any(axis=None):
        raise ValueError("Both comparisons must cover the same cells")
    return paired.groupby(
        ["task_family", "control", "training_size"], observed=True, as_index=False
    ).agg(datasets=("dataset_id", "nunique"), all_predictors=("advantage", "mean"),
          without_linear=("advantage_without_linear", "mean"))


def budget_summary(data):
    """Keep misses in the denominator. Report incomplete series separately."""
    if data.empty:
        return pd.DataFrame()
    out = []
    for (control, model), part in data.groupby(["control", "model_id"], observed=True):
        ok = part.loc[part.complete]
        row = dict(control=control, model_id=model, complete=len(ok), incomplete=len(part) - len(ok))
        if not ok.empty:
            row.update(fewer_labels=int(ok.label_saving.gt(0).sum()),
                       same_budget=int(ok.label_saving.eq(0).sum()),
                       more_labels=int(ok.label_saving.lt(0).sum()),
                       target_missed=int(ok.label_saving.isna().sum()),
                       control_caught_up=int(ok.crossover_budget.notna().sum()),
                       control_never_behind=int(ok.crossover_status.eq("Control never behind").sum()),
                       answers_ahead_at_last=int(ok.crossover_status.eq("Answers ahead at last budget").sum()))
        out.append(row)
    return pd.DataFrame(out)


def score_table(per, *, predictors, cfg):
    """Absolute score per dataset, input and budget, averaged over the complete predictor panel.

    Every dataset contributes its budgets up to 2,048 rows. The seven larger tables also
    contribute the budgets of the extended curve. ``input`` is one of the text inputs or
    ``structured`` for the matching baseline on the same draws.
    """
    from study.group_b_views import dataset_rows, with_family

    if per.empty:
        return pd.DataFrame()
    selected = cfg["curves"]["main"]["datasets"]
    datasets = list(dataset_rows()) if selected == "all_selected" else list(selected)
    if not predictors or len(set(predictors)) != len(predictors):
        raise ValueError("B5 requires distinct predictors")
    # Define the grid from the study plan. Inferring it from observed means hides
    # a missing size when the last draw is absent for every input at that size.
    plan = pd.DataFrame([(d, n) for d in datasets for n in planned_sizes(d, cfg=cfg)],
                        columns=["dataset_id", "training_size"])
    arms = [ANSWERS, *CONTROLS]
    keep = per[per.representation.isin(arms) & per.model_id.isin(predictors)].merge(
        plan, on=["dataset_id", "training_size"], validate="many_to_one")
    tasks = keep[["dataset_id", "task_type"]].drop_duplicates()
    if (tasks.dataset_id.duplicated().any() or tasks.task_type.isna().any()
            or set(tasks.dataset_id) != set(datasets)):
        raise ValueError("B5 requires one task type for every planned dataset")
    keys = ["dataset_id", "task_type", "model_id", "training_size"]
    if not np.isfinite(keep[["baseline", "raw_gain"]].to_numpy(float)).all():
        raise ValueError("Non-finite score in the label-budget grid")
    means = over_draws(keep, cfg)
    # Opposing baseline errors can cancel when averaged over draws.
    base = keep.pivot(index=[*keys, "draw"], columns="representation", values="baseline").reindex(columns=arms)
    if not np.allclose(base.to_numpy(float), base.to_numpy(float)[:, :1], rtol=0, atol=1e-12):
        raise ValueError("Every input needs the same structured baseline on each draw")
    means["score"] = means.baseline + means.raw_gain
    want = plan.merge(tasks, on="dataset_id").merge(pd.DataFrame({"model_id": list(predictors)}), how="cross")
    index = pd.MultiIndex.from_frame(want[keys])
    wide = means.pivot(index=keys, columns="representation", values="score").reindex(index=index, columns=arms)
    if not np.isfinite(wide.to_numpy(float)).all():
        raise ValueError("The label-budget grid needs every input and predictor at each planned budget")
    wide["structured"] = means[means.representation.eq(ANSWERS)].set_index(keys).baseline
    groups = wide.groupby(level=["dataset_id", "task_type", "training_size"])
    table = groups.mean().reset_index().melt(id_vars=["dataset_id", "task_type", "training_size"],
                                             var_name="input", value_name="score")
    return with_family(table)


def advantage_table(scores, control=REFERENCE):
    """Answers minus one control per dataset and budget, from `score_table`."""
    wide = scores.pivot(index=["dataset_id", "task_type", "task_family", "training_size"],
                        columns="input", values="score")
    return (wide[ANSWERS] - wide[control]).rename("advantage").reset_index()
