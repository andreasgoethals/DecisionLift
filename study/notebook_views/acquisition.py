"""B6 transfer and call allocation. All summaries give one vote to each dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd

from decisionlift.evaluations.common.gains import task_family
from study.acquisition_policies import PRIMARY_BUDGET

_NAMES = {"ridge": "Ridge", "boosted": "Boosted trees", "length": "Length",
          "uncertainty": "Uncertainty", "random": "Random", "mean": "Mean",
          "shortest": "Shortest", "causilo_1_5": "Causilo 1.5", "ridge_row_weight": "Ridge (rows)"}


def transfer_tables(data):
    ds = data["dataset_evaluation"].groupby(
        ["dataset_id", "view", "strategy"], observed=True)[["pair_accuracy", "absolute_error"]].mean()
    ds = ds.reset_index().groupby(["view", "strategy"], as_index=False, observed=True).agg(
        datasets=("dataset_id", "size"), correct_order=("pair_accuracy", "mean"),
        absolute_error=("absolute_error", "mean"), median_error=("absolute_error", "median"))
    scores = data["dataset_evaluation"]
    # One vote per dataset even if some observed pairs were tied.
    within = scores.assign(family=scores.task_type.map(task_family)).groupby(
        ["dataset_id", "view", "strategy", "family"], observed=True).within_family_accuracy.mean()
    within = within.groupby(["view", "strategy", "family"], observed=True).mean().unstack()
    ds = ds.join(within.add_prefix("within_"), on=["view", "strategy"])
    col = data["column_evaluation"]
    col = col.assign(family=col.task_type.map(task_family)).groupby(
        ["dataset_id", "family", "strategy"], observed=True)[["loss", "regret", "pair_accuracy"]].mean()
    col = col.reset_index().groupby(["family", "strategy"], as_index=False, observed=True).agg(
        datasets=("dataset_id", "size"), score_lost=("loss", "mean"),
        avoidable_loss=("regret", "mean"), correct_order=("pair_accuracy", "mean"))
    return ds, col


def display_budgets(data):
    """Identical masks have no policy effect at zero or full budget."""
    summary = data["budget_summary"].copy()
    ends = summary.budget.isin([0, 100])
    for column in summary.filter(regex="^(loss_)?over_(random|coverage)(_low|_high)?$"):
        if not np.allclose(summary.loc[ends, column], 0, atol=1e-10):
            raise ValueError(f"Different budget endpoints in {column}")
        summary.loc[ends, column] = 0.0
    return summary


def budget_table(data):
    s = data["budget_summary"]
    columns = [
        "family", "view", "strategy", "datasets", "gain", "cache_gain", "new_gain",
        "over_random", "over_random_low", "over_random_high", "over_coverage", "over_coverage_low", "over_coverage_high",
        "gain_retained", "new_gain_retained", "new_saving", "total_saving",
    ]
    return s.loc[s.budget.eq(PRIMARY_BUDGET), [c for c in columns if c in s]].reset_index(drop=True)


def policy_comparison(budgets):
    """Put the primary random comparison before the secondary coverage control."""
    selected = budgets[budgets.view.eq("joint") & budgets.strategy.eq("ridge")]
    if selected.duplicated("family").any():
        raise ValueError("Several joint ridge estimates at the primary budget")
    rows = []
    for _, row in selected.iterrows():
        for key in ("random", "coverage"):
            column = "over_" + key
            if column not in selected:
                continue
            rows.append(dict(metric="R²" if row.family == "regression" else "AUC",
                             datasets=int(row.datasets), reference=key, difference=row[column],
                             low=row.get(column + "_low", np.nan), high=row.get(column + "_high", np.nan),
                             total_saved=f"{row.total_saving:.1%}"))
    return pd.DataFrame(rows)


def predictor_table(data):
    """Primary comparison by downstream learner. Match exactly before averaging."""
    c = data["budget_folds"]
    keys = ["dataset_id", "task_type", "model_id", "provider", "outer_fold"]
    main = c[c.budget.eq(PRIMARY_BUDGET) & c.view.eq("joint")]
    paired = main[main.strategy.eq("ridge")].merge(
        main.loc[main.strategy.eq("random"), [*keys, "score"]].rename(columns={"score": "random"}),
        on=keys, how="outer", validate="one_to_one", indicator=True)
    if paired.empty or not paired._merge.eq("both").all():
        raise ValueError("Incomplete paired selector results")
    paired["family"] = paired.task_type.map(task_family)
    paired["selected_gain"] = paired.score - paired.baseline
    paired["random_gain"] = paired.random - paired.baseline
    paired["over_random"] = paired.score - paired.random
    paired["full_gain"] = paired.full - paired.baseline
    metrics = ["selected_gain", "random_gain", "over_random", "full_gain"]
    groups = ["family", "model_id"]
    by_dataset = paired.groupby([*groups, "dataset_id"], observed=True)[metrics].mean()
    return by_dataset.groupby(groups, observed=True)[metrics].mean().reset_index()


def allocation_checks(data):
    """Match the 25% replay to random and the warm cache, preserving every observed fit."""
    c = data["budget_folds"]
    keys = ["dataset_id", "task_type", "view", "model_id", "provider", "outer_fold"]
    paid = c[c.budget.eq(PRIMARY_BUDGET)]
    selected = paid.loc[paid.strategy.eq("ridge"), [*keys, "score", "baseline"]]
    if selected.empty:
        raise ValueError("Missing ridge replay")
    for name, reference in [
        ("random", paid[paid.strategy.eq("random")]),
        ("cached", c[c.strategy.eq("ridge") & c.budget.eq(0)]),
    ]:
        selected = selected.merge(reference[[*keys, "score"]].rename(columns={"score": name}),
                                  on=keys, how="outer", validate="one_to_one", indicator=True)
        if not selected._merge.eq("both").all():
            raise ValueError(f"Incomplete paired {name} replay")
        selected = selected.drop(columns="_merge")
    selected["family"] = selected.task_type.map(task_family)
    selected["cache_gain"] = selected.cached - selected.baseline
    selected["new_gain"] = selected.score - selected.cached
    selected["over_random"] = selected.score - selected.random
    effects = ["over_random", "cache_gain", "new_gain"]
    groups = ["family", "view", "dataset_id"]
    # Collapse folds first. Taking a median over folds would answer a different question.
    pairs = selected.groupby([*groups, "model_id", "provider"], observed=True)[effects].mean()
    by_model = pairs.groupby([*groups, "model_id"], observed=True)
    by_table = pairs.groupby(groups, observed=True)[effects].mean()
    medians = by_model.over_random.median().groupby(groups, observed=True).mean()
    by_table["median_provider"] = medians
    nonlinear = pairs.loc[pairs.index.get_level_values("model_id") != "linear", "over_random"]
    by_table["without_linear"] = nonlinear.groupby(groups, observed=True).mean()
    rows = []
    for (family, view), subset in by_table.groupby(["family", "view"], observed=True):
        delta = subset.over_random
        omitted = (delta.sum() - delta) / (len(delta) - 1) if len(delta) > 1 else delta * np.nan
        rows.append(dict(family=family, view=view, datasets=len(delta),
                         wins=int((delta > 1e-12).sum()), **subset.mean().to_dict(),
                         omit_min=omitted.min(), omit_max=omitted.max()))
    return pd.DataFrame(rows), by_table.reset_index()
