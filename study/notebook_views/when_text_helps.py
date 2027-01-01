"""B6 figures: when and for whom do decision features help?

Reads the B6 study export through `group_b_views`. Every
function yields ``(figure, name, caption)`` and yields nothing for an empty table. Descriptive
and observational: associations, not causal effects; no decision model is selected.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import offset_copy

from decisionlift.reporting import layout, style
from study.notebook_views.group_b import (
    PREDICTORS,
    TASK_UNITS,
    _dataset_labels,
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
    "baseline_headroom": "baseline headroom",
    "a1_consensus_agreement": "A1 cross-model agreement",
    "a1_mean_top_probability": "A1 mean top probability",
}
INPUT_SETS = {"pre_extraction": "Text length",
              "label_free": "Length + agreement",
              "post_extraction": "Length + full redundancy"}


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
    fig.set_layout_engine("constrained", rect=(0, 0, .978, 1))
    for i, (family, order) in enumerate(rows.items()):
        ax = axes[i, 0]
        shade_rows(ax, len(order))
        support = offset_copy(ax.get_yaxis_transform(), fig=fig, x=35, units="points")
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
                ax.text(1.025, j, count, transform=support, va="center", ha="left",
                        fontsize=7.2, color=style.PREDICTOR_INK)
        _dataset_labels(ax, order, fields)
        ax.set_title(f"{family.title()}   ·   {TASK_UNITS[family]} lost on removal", fontsize=8.2, loc="left")
        if "leading_predictors" in table:
            ax.text(1.025, 1.035, "Drop", fontsize=7.2, weight="bold", transform=ax.transAxes)
            ax.text(1.025, 1.035, "First", fontsize=7.2, weight="bold",
                    transform=offset_copy(ax.transAxes, fig=fig, x=35, units="points"))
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


def describe_length_rule(reference):
    """Explain how often the only pre-call rule changes a purchase decision."""
    if reference.empty:
        return
    selected = reference.recommended.sum()
    helpful = reference.positive.sum()
    errors = reference.groupby("model_id")[["length_error", "mean_error"]].mean()
    text = (f"Text length alone suggested using answers in **{selected} of {len(reference)}** "
            f"dataset and predictor comparisons. Measured gains were positive in **{helpful}**. ")
    if selected == len(reference):
        text += "This rule saved no calls. "
    reading(text + f"It improved on the mean gain of the other datasets in absolute error for "
            f"**{errors.length_error.lt(errors.mean_error).sum()} of {len(errors)}** predictors.")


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
    short = {"pre_extraction": "Length only",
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
        ink = style.MODE_COLORS["both"] if input_set == "pre_extraction" else style.PREDICTOR_INK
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
        "alone or with one more property. Only length is available before requesting answers. "
        "Agreement and redundancy describe answers already obtained. "
        + ("The table shows Spearman correlations between predicted and observed gains, calculated "
           "separately for each predictor. Brown denotes negative associations and teal positive ones."
           if has_rho else "Regret estimates are unavailable."))
