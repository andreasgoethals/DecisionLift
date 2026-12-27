"""A cross-test behaviour profile and the associations that matter for interpreting it."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter

from decisionlift.evaluations.A import synthesis as synth
from decisionlift.reporting import layout, style
from study.notebook_views.decision_diagnostics import (
    dataset_rows,
    distribution,
    distribution_key,
    row_guides,
    short,
)

# Keep all planned associations in the accompanying table, even where one measure is part of another.
CORRELATION_KEYS = ("quality_percentile", "classification_auc", "regression_spearman", "log_loss", "ece",
                    "mean_top_probability", "consensus_agreement", "wording_excess", "field_order_excess",
                    "option_order_excess", "encoder_spearman", "parameters_billion")

HEADS = {
    "classification_auc": "Class\nAUC ↑",
    "regression_spearman": "Regression\nρ ↑",
    "ece": "Calibration\nerror ↓",
    "wording_excess": "Wording\nchange ↓",
    "field_order_excess": "Field order\nchange ↓",
    "option_order_excess": "Option order\nchange ↓",
    "informative": "Reversal\ntestable",
    "following": "Follows\nmeaning",
    "encoder_spearman": "Distance\nρ",
}
COMPARISONS = {
    "log_loss": "Classification log loss",
    "ece": "Calibration error",
    "mean_top_probability": "Top answer probability",
    "consensus_agreement": "Agreement with peers",
    "wording_excess": "Change after rewording",
    "field_order_excess": "Change after field reversal",
    "option_order_excess": "Change after option reversal",
    "encoder_spearman": "Encoder similarity",
    "parameters_billion": "Verified parameter count",
}


def model_order(measures: pd.DataFrame) -> list[str]:
    """Order by within-dataset A1 quality percentile. Other tests cannot change this order."""
    return list(measures.sort_values("quality_percentile", ascending=False, kind="stable").provider)


def model_fingerprint(measures: pd.DataFrame, *, reversal: pd.DataFrame | None = None):
    """Values in native units, lightly shaded by within-column rank where direction is defined."""
    if measures.empty or measures.quality_percentile.isna().all():
        return
    order = model_order(measures)
    table = measures.set_index("provider").reindex(order)
    # Reversal has its own denominator. It cannot change the row order or
    # stand in for the independent rank-based analyses below.
    has_reversal = reversal is not None and not reversal.empty
    if has_reversal:
        tests = reversal.set_index("component", verify_integrity=True)
        if set(order) != set(tests.index):
            raise ValueError("Answer and reversal profiles have different model rosters")
        table = table.join(tests[["informative", "following", "following_n", "following_total"]])
    keys = [k for k in HEADS if k in table and (table[k].notna().any() or k == "following")]
    if not keys:
        return
    cmap = plt.get_cmap(style.SYNTH_STANDING_CMAP)
    fig, ax = plt.subplots(figsize=(style.PAPER_SPAN, .89 + .167 * len(order)))
    groups = []
    for j, key in enumerate(keys):
        # Ties get the same shade. Keep descriptive quantities and missing values separate.
        values = table[key]
        is_reversal = key in ("informative", "following")
        direction = 0 if is_reversal else synth.MEASURE_DIRECTION[key]
        rank = values.rank(ascending=direction > 0, method="average")
        n = values.count()
        for i, provider in enumerate(order):
            value = values[provider]
            shade = style.BACKGROUND_COLOR if i % 2 else style.ROW_BAND
            if direction and np.isfinite(value) and n > 1:
                shade = cmap(.22 + .56 * (rank[provider] - 1) / (n - 1))
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=shade,
                                   edgecolor=style.BACKGROUND_COLOR, linewidth=.75))
            text = f"{value:.3f}" if np.isfinite(value) else "—"
            ink = style.PAPER_INK
            if is_reversal:
                if key == "following" and table.at[provider, "following_n"] < table.at[provider, "following_total"]:
                    text = f'{int(table.at[provider, "following_n"])}/{int(table.at[provider, "following_total"])}'
                    ink = style.COVERAGE_INK
                elif np.isfinite(value):
                    text = f"{value:.1%}"
            ax.text(j, i, text, ha="center", va="center", fontsize=7.5, color=ink)
        phase = "A2" if is_reversal else synth.MEASURE_BLOCK[key][:2]
        if not groups or groups[-1][0] != phase:
            groups.append((phase, j))
    ax.set_xlim(-.5, len(keys) - .5)
    ax.set_ylim(len(order) - .5, -.5)
    ax.set_yticks(range(len(order)), [short(p) for p in order], fontsize=8)
    ax.set_xticks(range(len(keys)), [HEADS[k] for k in keys], fontsize=7.5)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=3)
    ax.spines[:].set_visible(False)
    labels = {"A1": "A1   ·   Outcomes", "A2": "A2   ·   Presentation and meaning" if has_reversal else "A2   ·   Presentation", "A3": "A3"}
    for i, (phase, start) in enumerate(groups):
        end = groups[i + 1][1] if i + 1 < len(groups) else len(keys)
        if start:
            ax.axvline(start - .5, color=style.BACKGROUND_COLOR, lw=3, zorder=4)
        head = labels[phase] if end - start >= 2 else phase
        ax.annotate(head, xy=((start + end - 1) / 2, 1), xycoords=ax.get_xaxis_transform(),
                    xytext=(0, 25), textcoords="offset points", ha="center", va="center",
                    fontsize=8.5, fontweight="semibold")
    fig.legend(handles=[
        Patch(facecolor=cmap(.78), label="Better position in column"),
        Patch(facecolor=cmap(.22), label="Worse position in column"),
        Patch(facecolor=style.ROW_BAND, label="Descriptive only"),
    ], loc="outside lower center", ncol=3, fontsize=7.5)
    note = (" Reversal columns give the mean testable share and the conditional meaning score across "
            "eligible datasets. Counts replace partial scores and report coverage." if has_reversal else "")
    yield fig, "model_fingerprint", (
        "Rows follow the mean within-dataset percentile for A1 discrimination. A1 columns report median "
        "classification AUC, regression rank correlation and classification calibration error. A2 shows "
        f"mean total variation above unchanged repeats for joint requests.{note} A3 compares the ranking of text "
        "distances from individual fields with those from frozen encoders. Arrows mark the preferred direction. "
        "Shading compares positions within a column. Values retain their original units."
    )


def measure_correlations(correlations: pd.DataFrame, measures: pd.DataFrame):
    """One interval per association with quality. Omit the two inputs used to define quality."""
    if correlations.empty:
        return
    records = {r.right if r.left == "quality_percentile" else r.left: r for r in correlations.itertuples()
               if "quality_percentile" in (r.left, r.right)}
    keys = [key for key in COMPARISONS if key in records and np.isfinite(records[key].rho)]
    if not keys:
        return
    fig, ax = plt.subplots(figsize=style.SYNTH_CORRELATION_SIZE)
    row_guides(ax, len(keys))
    for i, key in enumerate(keys):
        row = records[key]
        if np.isfinite([row.ci_low, row.ci_high]).all():
            ax.hlines(i, row.ci_low, row.ci_high, color=style.TOTAL_COLOR, lw=1.35)
        ax.scatter(row.rho, i, s=35, color=style.A2_DIAGNOSTIC_COLORS[0],
                   edgecolor=style.BACKGROUND_COLOR, linewidth=.6, zorder=3)
        suffix = f"  ({row.models})" if row.models < len(measures) else ""
        ax.text(1.02, i, f"{row.rho:+.2f}" + suffix, fontsize=8, va="center", transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(keys)), [COMPARISONS[k] for k in keys], fontsize=8)
    ax.axvline(0, color=style.MEDIAN_COLOR, lw=.9, ls="--")
    ax.set_xlim(-1.06, 1.06)
    ax.set_xticks([-1, -.5, 0, .5, 1])
    ax.set_xlabel("Rank correlation with answer quality across models")
    fig.suptitle("Which properties go with a higher answer quality rank?", x=.01, ha="left")
    fig.supxlabel("Lines show descriptive 95% intervals from resampling models.", fontsize=8)
    yield fig, "measure_correlations", (
        "Each dot gives the Spearman correlation of a model property with mean within-dataset quality "
        f"percentile. The analysis uses up to {len(measures)} models. Parentheses give smaller sample sizes. "
        "Lines span the middle 95% of bootstrap estimates over models. The two measures used to construct "
        "the quality percentile appear only in the accompanying correlation table."
    )


def dataset_model_quality(matrix: pd.DataFrame, profile: pd.DataFrame):
    """Compare model spread with wording sensitivity for the same dataset."""
    if matrix.empty:
        return
    prof = profile.set_index("dataset_id").reindex(matrix.index)
    has_a2 = prof.wording_excess.notna().any()
    widths = [2.4, 1] if has_a2 else [1]
    fig, grid = plt.subplots(1, len(widths), sharey=True, squeeze=False, figsize=style.SYNTH_DATASET_SIZE,
                             gridspec_kw={"width_ratios": widths})
    fig.suptitle("Which datasets distinguish the models?", x=.01, ha="left")
    ax = grid[0, 0]
    for panel in grid[0]:
        row_guides(panel, len(prof))
        layout.task_rules(panel, prof.task)
    for i, values in enumerate(matrix.to_numpy(float)):
        distribution(ax, i, values)
    for regression, reference in ((False, .5), (True, 0)):
        rows = np.flatnonzero(prof.task.eq("regression") == regression)
        if rows.size:
            ax.vlines(reference, rows.min() - .5, rows.max() + .5, color=style.WINDOW_COLOR, ls="--", lw=.9)
    dataset_rows(ax, prof.name, prof.task)
    ax.set_xlim(min(-.05, float(prof.low.min()) - .05), 1.04)
    ax.set_title("Answer quality across models")
    ax.set_xlabel("Classification AUC or regression ρ")
    if has_a2:
        sensitivity = grid[0, 1]
        sensitivity.barh(np.arange(len(prof)), prof.wording_excess, color=style.TOTAL_COLOR, height=.54)
        sensitivity.set_title("Rewording")
        sensitivity.set_xlabel("Median excess TV")
        sensitivity.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        sensitivity.locator_params(axis="x", nbins=3)
    handles = distribution_key("models") + [Line2D([], [], color=style.WINDOW_COLOR, ls="--", label="Chance")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=7.5)
    caption = ("Each row shows model scores from the joint text. The dashed line marks chance class separation "
               "(AUC 0.5) on classification tasks and zero rank correlation on regression tasks. "
               "Rows are ordered within task by median score.")
    if has_a2:
        caption += (" Bars give the median change across models after rewording, measured in total variation "
                    "above the change observed on unchanged repeats.")
    yield fig, "dataset_model_quality", caption


def strands_lines(position: pd.DataFrame) -> list[str]:
    """Plain-text summary lines of one model's cohort position (for the printed report)."""
    lines = []
    for row in position.itertuples():
        label = synth.MEASURE_LABELS.get(row.measure, row.measure)
        if not np.isfinite(row.value):
            lines.append(f"{label}: not measured ({row.models} other models measured).")
            continue
        lines.append(f"{label}: {row.value:.3f} (cohort median {row.cohort_median:.3f}, others "
                     f"{row.others_min:.3f}-{row.others_max:.3f}; "
                     + (f"{int(row.rank_best)} of {row.models} from the best)." if np.isfinite(row.rank_best)
                        else f"{int(row.rank_high)} of {row.models} from the highest)."))
    return lines
