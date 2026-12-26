"""B6 transfer and call allocation. All summaries give one vote to each dataset."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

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
_FONT = 7.5
# Column, marker, filled, legend label. Shape names the pairs, colour names the rule.
_PAIR_GROUPS = [("correct_order", "o", True, "All pairs"),
                ("within_classification", "s", False, "Classification pairs"),
                ("within_regression", "^", False, "Regression pairs")]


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


def _value_text(value, percent):
    if percent:
        return f"{value:.0%}"
    text = f"{value:+.4f}"
    return "0.0000" if float(text) == 0 else text.replace("-", "−")


def _dots(ax, table, groups, order, *, percent=False):
    """One row per rule. Stems start at chance (accuracy) or zero (signed loss)."""
    reference = .5 if percent else 0.
    table = table.reindex(order)  # An unmeasured rule stays visible as n/a.
    offsets = np.linspace(-.27, .27, len(groups)) if len(groups) > 1 else [0.]
    shown = []
    ax.axvline(reference, linestyle=":" if percent else "-", lw=.9,
               color=style.TOTAL_COLOR, zorder=1)
    for i, method in enumerate(order):
        ink = _INK[method]
        for offset, (column, marker, filled, _) in zip(offsets, groups):
            y, value = i + offset, float(table.at[method, column])
            if not np.isfinite(value):
                ax.annotate("n/a", (reference, y), xytext=(6, 0), textcoords="offset points",
                            color=style.REMOVED_COLOR, va="center", size=_FONT)
                continue
            shown.append(value)
            ax.hlines(y, reference, value, color=ink, lw=1.6, alpha=.45, zorder=2)
            ax.plot(value, y, ls="none", marker=marker, ms=4.8, mec=ink, mew=1.1,
                    mfc=ink if filled else "white", zorder=3)
            # Labels point away from the stem, except beside the left edge of the accuracy axis.
            left = value < reference and not (percent and value < .15)
            ax.annotate(_value_text(value, percent), (value, y),
                        xytext=(-6 if left else 6, 0), textcoords="offset points",
                        ha="right" if left else "left", va="center", color=ink, size=_FONT)
    ax.set_yticks(range(len(order)), [_NAMES[m] for m in order])
    ax.set_ylim(len(order) - .5, -.5)
    layout.light_grid(ax, axis="x")
    if percent:
        ax.set_xlim(0, 1.12)
        ax.set_xticks([0, .25, .5, .75, 1], ["0", "25", "50", "75", "100"])
    else:
        low, high = min([0., *shown]), max([0., *shown])
        span = max(high - low, 1e-4)
        ax.set_xlim(low - span * (.5 if low < 0 else .04),
                    high + span * (.5 if high > 0 or low == 0 else .04))
        ax.locator_params(axis="x", nbins=4)
    ax.tick_params(length=0, labelsize=_FONT)


def _dataset_count(table):
    counts = table.datasets.dropna()
    return f"  ·  {int(counts.max())} datasets" if len(counts) else ""


def transfer(ds, col):
    """Show the ordering task and the cost of the concrete omission choice."""
    # Summaries saved before the within-family split contain only the all-pairs column.
    groups = [group for group in _PAIR_GROUPS if group[0] in ds]
    fig, grid = plt.subplots(2, 2, layout="constrained", figsize=(style.WIDTH_FULL, 4.0),
                             gridspec_kw={"height_ratios": [1.7, 1]})
    for j, (view, title) in enumerate([("joint", "a   Joint question"),
                                       ("both", "b   Joint + separate questions")]):
        ax = grid[0, j]
        subset = ds[ds.view.eq(view)].set_index("strategy")
        _dots(ax, subset, groups, ["ridge", "length", "mean"], percent=True)
        ax.set_title(title + _dataset_count(subset), fontsize=8.5, loc="left")
        ax.set_xlabel("Dataset pairs ordered correctly (%)", fontsize=_FONT)
    for j, (family, unit) in enumerate([("classification", "AUC"), ("regression", "R²")]):
        ax = grid[1, j]
        subset = col[col.family.eq(family)].set_index("strategy")
        _dots(ax, subset, [("score_lost", "o", True, "")], ["ridge", "shortest", "random"])
        ax.set_title(f"{'cd'[j]}   {family.title()}{_dataset_count(subset)}",
                     fontsize=8.5, loc="left")
        ax.set_xlabel(f"{unit} lost after omission (lower is better)", fontsize=_FONT)
    ink = style.PREDICTOR_INK
    handles = [Line2D([], [], ls="none", marker=marker, ms=4.8, mec=ink, mew=1.1,
                      mfc=ink if filled else "white", label=label)
               for _, marker, filled, label in groups]
    handles.append(Line2D([], [], ls=":", lw=.9, color=style.TOTAL_COLOR, label="Chance (a, b)"))
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles),
               fontsize=_FONT, columnspacing=1.6)
    split = ("Squares and triangles restrict the comparison to pairs within classification "
             "or within regression. " if len(groups) == len(_PAIR_GROUPS) else "")
    yield fig, "b6_transfer", (
        "Forecasts for unseen datasets, made before requesting answers. "
        "(a, b) Percentage of dataset pairs ordered correctly by gain from decision features, "
        "where gain is the share of the baseline score gap closed. Both datasets in a pair are "
        "excluded from fitting. Equal true gains are excluded and tied forecasts count half. "
        f"{split}"
        "Ridge uses text length, missing and repeated text, the number of text fields and the "
        "task family. Length uses median text length only. Mean forecasts the same gain for "
        "both datasets, which gives 50% by definition. "
        "(c, d) Score with all separate answers minus the score after omitting one field's "
        "answers and refitting, for datasets with at least two text fields. Negative values "
        "mean that the score rose. Ridge selects the field using text descriptors and omission "
        "results from other datasets, Shortest selects the lowest median text length, and "
        "Random is the average over all fields. Results are averaged over tabular predictors "
        "and decision models within each dataset, then equally across datasets. Points are "
        "means, shown without intervals."
    )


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
        "over_random", "over_coverage", "over_coverage_low", "over_coverage_high",
        "gain_retained", "new_gain_retained", "new_saving", "total_saving",
    ]
    return s.loc[s.budget.eq(PRIMARY_BUDGET), [c for c in columns if c in s]].reset_index(drop=True)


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
        ax.set_xlabel("Predicted benefit group", fontsize=_FONT)
        ax.set_ylabel("Log loss reduction" if not j else "Scaled MSE reduction", fontsize=_FONT)
        curve.set_title(f"{'cd'[j]}   {family.title()}", loc="left", fontsize=8.5)
        curve.axvline(PRIMARY_BUDGET, ls=":", lw=1, color=style.NON_TEXT_COLOR)
        curve.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"])
        curve.set_xlabel("New request budget (%)", fontsize=_FONT)
        curve.set_ylabel(f"Gain in {unit}", fontsize=_FONT)
        # The rank sensitivity preserves the ridge ordering. Show it in the
        # table, and keep the figure focused on the two matched controls.
        methods = ["ridge", "boosted", "random", "length", "uncertainty"]
        for k, method in enumerate(methods):
            series = part.loc[part.strategy.eq(method)].sort_values("budget")
            if series.empty:
                continue
            values = bins.loc[bins.strategy.eq(method)].groupby("quintile").gain.mean()
            if set(values.index) != set(range(1, 6)):
                raise ValueError("Incomplete quintile summary")
            kw = dict(color=_INK[method], ls="--" if method == "random" else "-",
                      marker="os^D.vx+*"[k], lw=1.35 if k < 2 else 1, markersize=3,
                      zorder=10-k, label=_NAMES[method])
            ax.plot(values.index, values, **kw)
            handles[method], = curve.plot(series.budget, series.gain, **kw)
        coverage = part.loc[part.strategy.eq("coverage")].sort_values("budget")
        if not coverage.empty:
            handles["coverage"], = curve.plot(
                coverage.budget, coverage.gain, color=style.COVERAGE_INK, marker="P", markersize=3,
                lw=1.2, ls="-.", label="Coverage", zorder=9)
        for panel in [ax, curve]:
            layout.light_grid(panel, axis="y")
            panel.tick_params(labelsize=_FONT, length=0)
            panel.axhline(0, color=style.NON_TEXT_COLOR, lw=.7, zorder=-1)
    fig.legend(handles=list(handles.values()), loc="lower center", ncol=3, frameon=False,
               fontsize=_FONT, handlelength=2, columnspacing=1.6)
    label = "Joint questions" if view == "joint" else "Joint and separate questions together"
    control = ("Coverage prioritises rows unlocked per request, without a benefit forecast. "
               if "coverage" in handles else "")
    yield fig, f"b6_replay_{view}", (
        f"{label}. Top panels group purchase-eligible rows by predicted benefit. The outcome "
        "is the reduction in held-out loss. Bottom panels show the gain over structured "
        "predictions for the whole test fold, averaged within datasets and then across them. "
        "A budget of zero still allows answers cached from training requests. The dotted line "
        "marks the primary budget of 25% of new requests. Random averages 100 orders. "
        f"{control}Uncertainty applies to classification. Classification loss uses natural logs."
    )
