"""B6 figures: when and for whom do decision features help?

Reads the B6 study export through `group_b_views`. Every
function yields ``(figure, name, caption)`` and yields nothing for an empty table. Descriptive
and observational: associations, not causal effects; no decision model is selected.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from decisionlift.reporting import layout, style
from study.notebook_views.group_b import (
    LETTERS,
    MARKERS,
    PREDICTORS,
    TASK_UNITS,
    _dataset_labels,
    _family_layout,
    _gain_color,
    _matrix,
    _side_value,
    _zero,
    reading,
    shade_rows,
)

PROPERTY_LABELS = {
    "n_rows": "rows", "log10_n_rows": "log10 rows", "n_text_fields": "text columns",
    "n_non_text_fields": "non-text columns", "n_classes": "classes",
    "median_text_chars": "median text length", "log10_median_text_chars": "log10 median text length",
    "missing_text_share": "empty-text share", "repeated_text_share": "repeated-text share",
    "unseen_text_share": "unique row-text share", "free_text_share": "free-text column share",
    "decision_redundancy_r2": "decision redundancy (all rows)",
    "pilot_redundancy_r2": "decision redundancy (200 rows/model)",
    "baseline_headroom": "baseline headroom",
    "a1_consensus_agreement": "A1 cross-model agreement",
    "a1_mean_top_probability": "A1 mean top probability",
}
DIAGNOSTIC_LABELS = {"standalone_classification_auc": "Classification\nAUC",
                     "standalone_regression_spearman": "Regression\nSpearman ρ",
                     "calibration_ece": "Calibration error\n(ECE)",
                     "consensus_distance": "Distance to\nconsensus",
                     "stability_excess_tv": "Excess change\nover replay"}
INPUT_SETS = {"pre_extraction": "Text length",
              "pilot": "Length + pilot redundancy",
              "label_free": "Length + agreement",
              "post_extraction": "Length + full redundancy"}
WITHIN = {"mean_top_probability": "Top probability", "consensus_distance": "Distance to consensus",
          "stability_excess_tv": "Change beyond replay", "meaning_following": "Meaning reversal ratio"}


def within_dataset_relations(table):
    """Within each dataset, compare decision models. Then average those correlations."""
    if table is None or table.empty or not table.status.eq("estimated").any():
        return
    if not table.outcome.eq("headroom_share").all() or table.duplicated(["model_id", "diagnostic"]).any():
        raise ValueError("Expected one headroom association per predictor and diagnostic")
    if set(table.diagnostic) - WITHIN.keys() or set(table.model_id) - set(PREDICTORS):
        raise ValueError("Register new B6 diagnostics and predictors before plotting")
    models = [m for m in PREDICTORS if m in set(table.model_id)]
    fig, axes = plt.subplots(2, 2, layout="constrained", figsize=style.B6_WITHIN_SIZE)
    for k, (diagnostic, title) in enumerate(WITHIN.items()):
        ax = axes.flat[k]
        part = table.loc[table.diagnostic.eq(diagnostic)].set_index("model_id")
        ax.set_title(f"{LETTERS[k]}   {title}", loc="left", fontsize=8, fontweight="semibold")
        ax.set_yticks(range(len(models)), [style.PREDICTOR_LABELS[m] for m in models], fontsize=7)
        ax.set_ylim(len(models) - .5, -.5)
        ax.set_xticks([-1, -.5, 0, .5, 1])
        ax.set_xlim(-1.04, 1.04)
        ax.tick_params(labelsize=7, length=0)
        _zero(ax)
        layout.light_grid(ax)
        for i, m in enumerate(models):
            if i % 2 == 0:
                ax.axhspan(i - .5, i + .5, color=style.ROW_BAND, linewidth=0, zorder=-2)
            if m not in part.index or part.loc[m, "status"] != "estimated":
                ax.text(.5, i, "unavailable", ha="center", va="center", fontsize=7,
                        transform=ax.get_yaxis_transform(), color=style.PREDICTOR_INK,
                        bbox=dict(boxstyle="square,pad=0.15", fc=style.ROW_BAND if i % 2 == 0 else "white", ec="none"))
                continue
            row = part.loc[m]
            ax.hlines(i, row.within_ci_low, row.within_ci_high, color=style.PREDICTOR_INK, lw=1.15)
            ax.scatter(row.mean_within_rho, i, marker=MARKERS[m], facecolor="white", s=18,
                       edgecolor=style.PREDICTOR_INK, linewidth=.9, zorder=3)
            ax.text(1.03, i, f"{row.mean_within_rho:+.2f} ({int(row.datasets)})",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=7)
    fig.supxlabel("Mean within-dataset Spearman correlation with the share of headroom gained", fontsize=8)
    yield fig, "b6_within_dataset", (
        "Each dataset ranks decision models by a behaviour and by the gain from their combined views. "
        "Points average these Spearman correlations equally across eligible datasets (counts in parentheses). "
        "Lines show 95% dataset bootstrap intervals. The reversal ratio compares distances before and "
        "after realignment. It is undefined when the answer never moves. These associations are descriptive."
    )


def headroom_and_associations(headroom, associations, *, name, what,
                              representation="decision/both/median"):
    """Keep the possible and realised gain on the same axis in each task family."""
    if headroom is None or headroom.empty:
        return
    fig, axes, families, rows, names = _family_layout(headroom, row_height=.29, extra=1.1)
    for ax, family in zip(axes, families):
        part = headroom[headroom.dataset_id.isin(d for d, _ in rows[family])].sort_values(
            "headroom", ascending=False)
        shade_rows(ax, len(part))
        _zero(ax)
        for i, row in enumerate(part.itertuples()):
            ax.barh(i, row.headroom, height=.54, color=style.GRID_COLOR)
            ax.barh(i, row.value, height=.32, color=_gain_color(row.value), zorder=2)
        _dataset_labels(ax, part.dataset_id, names)
        layout.light_grid(ax)
        ax.locator_params(axis="x", nbins=4)
        ax.set_title(family.title(), loc="left", fontsize=8.5)
        ax.set_xlabel(TASK_UNITS[family], fontsize=8)
    from matplotlib.patches import Patch

    fig.legend(handles=[Patch(color=style.GRID_COLOR, label="Gap to a perfect score"),
                        Patch(color=style.MODE_COLORS["both"], label="Gain with decision features")],
               loc="outside lower center", ncol=2, frameon=False, fontsize=7.5)
    yield fig, name, (
        f"{what}. Pale bars show one minus the structured baseline score. Dark bars show the change "
        "after adding both views, taking the median across decision models within each predictor. "
        "The two bars summarise their respective quantities by the median across predictors. "
        "AUC uses macro one-vs-rest averaging for multiclass outcomes. All raw gains are retained.")


def diagnostics_vs_usefulness(table, relations, *, name, what):
    """Distinguish outcome signal in answers from confidence and robustness."""
    if table is None or table.empty:
        return
    columns = [c for c in DIAGNOSTIC_LABELS if c in table and table[c].notna().any()]
    if not columns:
        return
    stats = relations.set_index("property") if relations is not None and not relations.empty else None
    primary = [c for c in columns if c.startswith("standalone_")]
    if not primary or stats is None:
        primary = columns[:2]
    plot_stats = stats is not None and set(stats.index) >= set(columns)
    fig = plt.figure(figsize=(style.WIDTH_FULL, 4.65 if plot_stats else 2.45), layout="constrained")
    grid = fig.add_gridspec(2 if plot_stats else 1, len(primary), height_ratios=[1.2, 1] if plot_stats else [1])
    for i, column in enumerate(primary):
        ax = fig.add_subplot(grid[0, i])
        ax.scatter(table[column], table.usefulness, s=24, c=style.MODE_COLORS["per_column"],
                   linewidths=.45, edgecolors="white", zorder=3)
        ax.set_xlabel(DIAGNOSTIC_LABELS[column].replace("\n", " "), fontsize=7.5)
        ax.set_ylabel("Gap closed by features" if i == 0 else "", fontsize=7.5)
        ax.yaxis.set_major_formatter("{x:.0%}")
        ax.tick_params(labelsize=7.3)
        ax.locator_params(nbins=5)
        ax.margins(.1)
        layout.light_grid(ax, axis="both")
    if plot_stats:
        ax = fig.add_subplot(grid[1, :])
        shade_rows(ax, len(columns))
        ax.set_xlim(-1.04, 1.04)
        _zero(ax)
        for i, c in enumerate(columns):
            rho = stats.loc[c, "spearman_rho"]
            if np.isfinite(rho):
                color = style.MODE_COLORS["per_column"] if c in primary else style.PREDICTOR_INK
                ax.barh(i, rho, color=color, height=.46)
            _side_value(ax, i, rho, fmt="+.2f")
        ax.set_yticks(range(len(columns)), [DIAGNOSTIC_LABELS[c].replace("\n", " ") for c in columns],
                      fontsize=7.2)
        ax.set_ylim(len(columns) - .5, -.5)
        ax.tick_params(length=0, labelsize=7.2)
        ax.set_xlabel("Rank correlation with gain across decision models", fontsize=7.5)
        layout.light_grid(ax)
    yield fig, name, (
        f"{what}. Each dot represents one of {len(table)} decision models. Horizontal axes describe "
        "answers from joint requests. The vertical axis measures the gain from adding separate and joint "
        "answers to tabular predictors, expressed as the mean share of the remaining gap closed across "
        "predictors and eligible datasets. "
        + ("Bars show exploratory Spearman correlations across models. The two blue bars correspond to "
           "the scatterplots above." if plot_stats else "These comparisons are exploratory."))


def column_refits(table, *, name, what):
    """Label the strongest observed field alongside the distribution of all other fields."""
    if table is None or table.empty:
        return
    from study.notebook_views.group_b import ordered_datasets

    ids, tasks, names = ordered_datasets(table.dataset_id)
    rows = {f: [d for d, t in zip(ids, tasks) if (t == "regression") == (f == "regression")]
            for f in style.TASK_FAMILIES}
    rows = {f: ds for f, ds in rows.items() if ds}
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), 1, squeeze=False, figsize=(style.WIDTH_FULL, style.MAX_HEIGHT),
                             layout="constrained", height_ratios=[len(r) for r in rows.values()])
    fig.get_layout_engine().set(rect=(0, 0, .978, 1))
    for i, (family, order) in enumerate(rows.items()):
        ax = axes[i, 0]
        shade_rows(ax, len(order))
        _zero(ax)
        fields = {}
        for j, dataset in enumerate(order):
            group = table[table.dataset_id.eq(dataset)].dropna(subset=["value"]).sort_values("value")
            if group.empty:
                continue
            best = group.iloc[-1]
            leaders = group[group.value.eq(best.value)]
            field = str(best["field"]) if "field" in best and isinstance(best["field"], str) else (
                f"field {int(best['text_column']) + 1}")
            field = field.replace("_", " ") if len(leaders) == 1 else f"{len(leaders)} tied"
            fields[dataset] = f"{names[dataset]}   ·   {field}"
            other = group[group.value.lt(best.value)]
            ax.scatter(other.value, np.full(len(other), j), s=12, color=style.NON_TEXT_COLOR,
                       edgecolor="white", linewidths=.4, zorder=2)
            ax.scatter(best.value, j, s=20, color=_gain_color(best.value), marker="D", edgecolor="white",
                       linewidths=.45, zorder=3)
            _side_value(ax, j, best.value)
            if "leading_predictors" in group:
                count = f"{best.leading_predictors}/{best.compared_predictors}" if len(leaders) == 1 else "—"
                ax.text(1.15, j, count, transform=ax.get_yaxis_transform(), va="center", ha="left",
                        fontsize=7.2, color=style.PREDICTOR_INK)
        _dataset_labels(ax, order, fields)
        ax.set_title(f"{family.title()}   ·   {TASK_UNITS[family]} lost without the field", fontsize=8.2, loc="left")
        if "leading_predictors" in table:
            for x, label in ((1.025, "Drop"), (1.15, "First")):
                ax.text(x, 1.035, label, fontsize=7.2, weight="semibold", transform=ax.transAxes)
        layout.light_grid(ax)
    yield fig, name, (
        f"{what}. Each mark compares separate answers from all fields with a refit that omits one "
        f"field's probabilities. The availability flag stays in both fits. For each of {len(ids)} datasets "
        "the diamond and label identify the field with the largest observed drop and grey dots mark "
        "the other fields. Drops are medians over decision models and then predictors. The last column "
        "counts predictors for which the named field has the largest positive drop without a tie. A field's "
        "contribution depends on the other fields retained.")


def describe_columns(columns):
    """Distinguish a consistent leading field from a large pooled drop."""
    valid = columns.loc[columns.compared_predictors.eq(len(PREDICTORS))]
    complete = valid.groupby("dataset_id").leading_predictors.max()
    if not complete.empty:
        reading(f"All {len(PREDICTORS)} predictors identified the same field as the largest positive "
                f"contributor on **{complete.eq(len(PREDICTORS)).sum()} of {len(complete)}** multi-field datasets. "
                "A large drop measures dependence on that field when the others remain available.")


def cohort_benefits(table, *, name, what, extremes=None):
    """Prioritise signals available before making a decision request.

    Confidence in answers and consensus need the very calls a policy might skip.
    Their complete tables remain in the notebook's numerical evidence.
    """
    if table is None or table.empty:
        return
    initial = table[table["mode"].eq("both")]
    specs = [("classification", "length", "Text length", "Log loss"),
             ("classification", "baseline_entropy", "Baseline uncertainty", "Log loss"),
             ("regression", "length", "Text length", "Scaled squared error")]
    panels = []
    for family, axis, title, loss in specs:
        data = initial[(initial.task_family == family) & (initial.axis == axis) &
                       (initial.cohort != "missing") & initial.mean_benefit.notna()].sort_values("cohort")
        if not data.empty:
            panels.append((family, axis, title, loss, data))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), squeeze=False, figsize=(style.WIDTH_FULL, 2.85),
                             layout="constrained")
    for j, (family, axis, title, loss, data) in enumerate(panels):
        ax = axes[0, j]
        x = np.arange(len(data))
        _zero(ax, "y")
        ax.vlines(x, data.low, data.high, color=style.NON_TEXT_COLOR, linewidth=1.6)
        ax.scatter(x, data.mean_benefit, s=28, color=style.MODE_COLORS["both"],
                   linewidths=.5, edgecolors="white", zorder=3)
        labels = []
        for row in data.itertuples():
            key = str(row.cohort).removeprefix("bin_").removesuffix(".0")
            label = {"0": "Low", "1": "2", "2": "3", "3": "High"}.get(key, key)
            labels.append(f"{label}\n({int(row.datasets)})")
        ax.set_xticks(x, labels)
        ax.set_xlim(-.5, len(data) - .5)
        ax.tick_params(labelsize=7.1, length=0)
        ax.set_ylabel(f"{loss} reduction", fontsize=7.3)
        ax.set_title(f"{family.title()}\n{title}", loc="left", fontsize=8.2)
        if extremes is not None and not extremes.empty:
            pairs = extremes.loc[extremes.task_family.eq(family) & extremes.axis.eq(axis), "high_minus_low"]
            if len(pairs):
                ax.set_xlabel(f"High helps more in {pairs.gt(0).sum()} of {len(pairs)} pairs",
                              fontsize=7.2, labelpad=5, fontweight="semibold")
        layout.light_grid(ax, axis="y")
    yield fig, name, (
        f"{what}. Each dot shows the reduction in held-out loss after adding both decision views. "
        "Positive values indicate improvement. Dots average eligible datasets and predictors and "
        "lines show the predictor range. Groups use text length or classification uncertainty "
        "available before extraction. Counts in parentheses give contributing datasets. Group "
        "composition can differ. The high versus low count compares the two outer bands only when "
        "both are observed for the same dataset and predictor. Regression error is scaled by the "
        "training target variance.")


def describe_pilot(predictions, reference=None):
    """A rule that always says yes cannot demonstrate a saving in calls."""
    pilot = predictions.loc[predictions.input_set.eq("pilot")].dropna(subset=["actual", "predicted"])
    if pilot.empty:
        return
    use = pilot.predicted.gt(0)
    helpful = pilot.actual.gt(0)
    text = (f"The pilot recommended using the answers in **{use.sum()} of {len(use)}** "
            f"dataset and predictor comparisons. The measured gain was positive in **{helpful.sum()}**.")
    if use.all():
        text += " It made the same choices as always using the answers, so it would have skipped no datasets."
    if reference is not None and not reference.empty:
        errors = reference.groupby("model_id")[["pilot_error", "mean_error"]].mean()
        text += (f" Using the pilot instead of predicting the mean gain on the other datasets reduced "
                 f"mean absolute error for **{errors.pilot_error.lt(errors.mean_error).sum()} "
                 f"of {len(errors)}** predictors.")
    reading(text)


def lodo(predictions, summary, *, name, what):
    """Show forecasts on an identity scale and quantify their ordering across held-out datasets."""
    if predictions is None or predictions.empty:
        return
    for table in (predictions, summary):
        if table is not None and not table.empty and (
                "outcome" not in table or not table.outcome.eq("headroom_share").fillna(False).all()):
            raise ValueError("B6 LODO figures require headroom-share predictions and regret")
    sets = [s for s in INPUT_SETS if s in set(predictions.input_set)]
    if set(predictions.input_set) != set(sets) or set(predictions.model_id) - set(PREDICTORS):
        raise ValueError("Register new B6 rule inputs and predictors before plotting")
    short = {"pre_extraction": "Length only", "pilot": "+ 200-row pilot",
             "label_free": "+ Agreement", "post_extraction": "+ Full redundancy"}
    has_regret = summary is not None and "regret" in summary and summary.regret.notna().any()
    has_rho = has_regret and "spearman_rho" in summary
    width, height = style.B6_RULE_SIZE
    fig = plt.figure(figsize=(width, height if has_rho else height * .6), layout="constrained")
    grid = fig.add_gridspec(2 if has_rho else 1, len(sets), height_ratios=[1.25, 1] if has_rho else [1])
    extent = predictions[["actual", "predicted"]].to_numpy(dtype=float)
    lo, hi = min(0., np.nanmin(extent)) - .03, max(1., np.nanmax(extent)) + .03
    for j, input_set in enumerate(sets):
        ax = fig.add_subplot(grid[0, j])
        part = predictions[predictions.input_set.eq(input_set)]
        ink = style.MODE_COLORS["both"] if input_set == "pilot" else style.PREDICTOR_INK
        ax.scatter(part.actual, part.predicted, s=13, color=ink, linewidths=.35,
                   edgecolors="white", alpha=.8, zorder=3)
        ax.plot([lo, hi], [lo, hi], ls="--", color=style.NON_TEXT_COLOR, lw=.9)
        ax.set(xlim=(lo, hi), ylim=(lo, hi))
        ax.set_aspect("equal", adjustable="box")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter("{x:.0%}")
        ax.locator_params(nbins=3)
        ax.tick_params(labelsize=7, length=0, labelleft=j == 0)
        ax.set_title(short[input_set], loc="left", fontsize=8, color=ink)
        ax.set_xlabel("Observed gain", fontsize=7.5)
        if j == 0:
            ax.set_ylabel("Predicted gain", fontsize=7.5)
        layout.light_grid(ax, axis="both")
    if has_rho:
        ax = fig.add_subplot(grid[1, :])
        models = [m for m in PREDICTORS if m in set(summary.model_id)]
        for model in models:
            rows = summary.loc[summary.model_id.eq(model) & summary.input_set.isin(sets)]
            for baseline in ("regret_always", "regret_never"):
                valid = rows[baseline].dropna().to_numpy(float)
                if len(valid) and not np.allclose(valid, valid[0]):
                    raise ValueError(f"LODO rules for {model} disagree on {baseline} for the shared cohort")
        values = summary.pivot(index="input_set", columns="model_id", values="spearman_rho")
        _matrix(ax, values.reindex(index=sets, columns=models).to_numpy(float), limit=1, fmt="+.2f")
        ax.set_xticks(range(len(models)), [style.PREDICTOR_LABELS[m] for m in models], fontsize=7.2)
        ax.set_yticks(range(len(sets)), [INPUT_SETS[s] for s in sets], fontsize=7.2)
        ax.set_title("Rank correlation across held-out datasets", loc="left", fontsize=8.3)
    yield fig, name, (
        f"{what}. Dots pair the observed and predicted shares of the gap closed on a held-out dataset "
        "for one predictor. The dashed line marks perfect forecasts. Each rule uses text length "
        "alone or with one more property. The pilot estimates redundancy on 200 rows per decision "
        "model. Agreement and full redundancy require answers across the dataset. "
        + ("The table shows Spearman correlations between predicted and observed gains, calculated "
           "separately for each predictor. Brown denotes negative associations and teal positive ones."
           if has_rho else "Regret estimates are unavailable."))
