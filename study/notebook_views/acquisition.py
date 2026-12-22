"""B6 transfer and call allocation. All summaries give one vote to each dataset."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from decisionlift.evaluations.common.gains import task_family
from decisionlift.reporting import layout, style
from study.acquisition_policies import PRIMARY_BUDGET

_NAMES = {"ridge": "Ridge", "boosted": "Boosted trees", "length": "Length",
          "uncertainty": "Uncertainty", "random": "Random", "mean": "Mean",
          "shortest": "Shortest", "causilo_1_5": "Causilo 1.5", "ridge_row_weight": "Ridge (rows)"}
_INK = {"ridge": style.MODE_COLORS["both"], "boosted": style.MODE_COLORS["per_column"],
        "length": style.MODE_COLORS["joint"], "shortest": style.MODE_COLORS["joint"],
        "uncertainty": style.EMBEDDING_COLORS["e5_small_v2_tar"], "random": style.PREDICTOR_INK,
        "mean": style.PREDICTOR_INK, "causilo_1_5": style.FAMILY_COLORS["B6"],
        "ridge_row_weight": style.NON_TEXT_COLOR}


def transfer_tables(data):
    ds = data["dataset_evaluation"].groupby(
        ["dataset_id", "view", "strategy"], observed=True)[["pair_accuracy", "absolute_error"]].mean()
    ds = ds.reset_index().groupby(["view", "strategy"], as_index=False, observed=True).agg(
        datasets=("dataset_id", "size"), correct_order=("pair_accuracy", "mean"),
        absolute_error=("absolute_error", "mean"))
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


def _dots(ax, table, column, order, *, percent=False):
    for i, method in enumerate(order):
        value = table.at[method, column]
        ax.hlines(i, 0, value, color=_INK[method], lw=2, alpha=.34)
        ax.plot(value, i, "o", ms=5, color=_INK[method])
        ax.annotate(f"{value:.1%}" if percent else f"{value:.4f}",
                    (value, i), xytext=(6, 0), textcoords="offset points",
                    color=_INK[method], va="center", size=7.5)
    ax.set_yticks(range(len(order)), [_NAMES[m] for m in order], fontsize=7.5)
    ax.set_ylim(len(order)-.5, -.5)
    values = table[column].to_numpy(float)
    span = max(np.ptp(values), abs(values.max()), 1e-4)
    ax.set_xlim(min(0, values.min() - span*.05), max(0, values.max()) + span*.45)
    if percent:
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter("{x:.0%}")
        ax.axvline(.5, linestyle=":", lw=.9, color=style.NON_TEXT_COLOR)
    layout.light_grid(ax, axis="x")
    ax.locator_params(axis="x", nbins=4)
    ax.tick_params(length=0, labelsize=7.5)


def transfer(ds, col):
    """Show the ordering task and the cost of the concrete omission choice."""
    fig, grid = plt.subplots(2, 2, layout="constrained", figsize=(style.WIDTH_FULL, 3.65))
    for j, (view, title) in enumerate([("joint", "a   Joint answers"), ("both", "b   Both views")]):
        ax = grid[0, j]
        subset = ds[ds.view.eq(view)].set_index("strategy")
        _dots(ax, subset, "correct_order", ["ridge", "length", "mean"], percent=True)
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.set_xlabel("Dataset pairs ordered correctly  ↑", fontsize=7.5)
    for j, (family, unit) in enumerate([("classification", "AUC"), ("regression", "R²")]):
        ax = grid[1, j]
        subset = col[col.family.eq(family)].set_index("strategy")
        _dots(ax, subset, "score_lost", ["ridge", "shortest", "random"])
        n = int(subset.datasets.iloc[0])
        ax.set_title(f"{'cd'[j]}   {family.title()}  ·  {n} datasets", fontsize=8.5, loc="left")
        ax.set_xlabel(f"{unit} lost after omitting one field  ↓", fontsize=7.5)
    yield fig, "b6_transfer", (
        "Which tables and text fields warrant a call? Top panels show how often a rule trained "
        "without either dataset orders their gains correctly. The dotted line marks chance. "
        "Bottom panels show the mean score lost after refitting without one field selected "
        "by a rule trained on other tables, by length or uniformly at random. Each table "
        "has equal weight. Joint uses one question on all fields. Both adds separate questions."
    )


def budget_table(data):
    s = data["budget_summary"]
    return s.loc[s.budget.eq(PRIMARY_BUDGET), [
        "family", "view", "strategy", "datasets", "gain", "gain_retained", "over_random",
        "over_random_low", "over_random_high", "new_saving", "total_saving", "loss_over_random",
    ]].reset_index(drop=True)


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


def allocation(data, *, view):
    summary = data["budget_summary"]
    rows = data["dataset_quintiles"]
    if view not in {"joint", "both"}:
        raise ValueError("Unknown budget view")
    fig, grid = plt.subplots(2, 2, figsize=(style.WIDTH_FULL, 4.65), layout="none")
    fig.subplots_adjust(left=.115, right=.985, bottom=.185, top=.932, hspace=.65, wspace=.37)
    handles = {}
    for j, family in enumerate(("classification", "regression")):
        ax, curve = grid[:, j]
        part = summary[summary.family.eq(family) & summary.view.eq(view)]
        bins = rows[rows.family.eq(family) & rows.view.eq(view)]
        if part.empty or bins.empty:
            raise ValueError("Both task families are required")
        unit = "AUC" if not j else "R²"
        ax.set_title(f"{'ab'[j]}   {family.title()}", loc="left", fontsize=8.5)
        ax.set_xticks(range(1, 6), ["Low", "2", "3", "4", "High"])
        ax.set_xlabel("Predicted benefit group", fontsize=7.5)
        ax.set_ylabel("Log loss reduction" if not j else "Scaled MSE reduction", fontsize=7.5)
        curve.set_title(f"{'cd'[j]}   {family.title()}", loc="left", fontsize=8.5)
        curve.axvline(PRIMARY_BUDGET, ls=":", lw=1, color=style.NON_TEXT_COLOR)
        curve.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"])
        curve.set_xlabel("New request budget (%)", fontsize=7.5)
        curve.set_ylabel(f"Gain in {unit}", fontsize=7.5)
        for k, method in enumerate(_NAMES):
            series = part.loc[part.strategy.eq(method)].sort_values("budget")
            if series.empty:
                continue
            values = bins.loc[bins.strategy.eq(method)].groupby("quintile").gain.mean()
            if set(values.index) != set(range(1, 6)):
                raise ValueError("Incomplete quintile summary")
            kw = dict(color=_INK[method], ls="--" if method == "random" else "-",
                      marker="os^D.vx+"[k], lw=1.35 if k < 2 else 1, markersize=3,
                      zorder=10-k, label=_NAMES[method])
            ax.plot(values.index, values, **kw)
            handles[method], = curve.plot(series.budget, series.gain, **kw)
        for panel in [ax, curve]:
            layout.light_grid(panel, axis="y")
            panel.tick_params(labelsize=7.2, length=0)
            panel.axhline(0, color=style.NON_TEXT_COLOR, lw=.7, zorder=-1)
    fig.legend(handles=list(handles.values()), loc="lower center", ncol=3, frameon=False,
               fontsize=7.4, handlelength=2, columnspacing=1.6)
    label = "Joint questions" if view == "joint" else "Joint and separate questions together"
    yield fig, f"b6_replay_{view}", (
        f"{label}. Top panels group purchase-eligible rows by predicted benefit. The outcome "
        "is the reduction in held-out loss. Bottom panels show the gain over structured "
        "predictions for the whole test fold, averaged within datasets and then across them. "
        "Zero allows training-cache hits. The dotted line marks the primary budget of 25% "
        "of new requests. Random averages 100 orders. Uncertainty applies to classification."
    )
