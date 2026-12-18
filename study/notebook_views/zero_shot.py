"""A1 compares stored probabilities with observed outcomes before any downstream fit."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from decisionlift.evaluations.A.zero_shot import (
    CLASSIFICATION_METRICS,
    REFERENCE_LABEL,
    REGRESSION_METRIC,
)
from decisionlift.reporting import layout, style
from study.notebook_views.decision_diagnostics import (
    _models,
    annotated_map,
    compact,
    dataset_columns,
    model_ticks,
    short,
)
from study.notebook_views.study import _ordered_datasets

DOT_COLOR = style.A2_DIAGNOSTIC_COLORS[0]


def _map_with_median(ax, frame, datasets, tasks, labels, names, *, cmap, norm, fmt):
    """Model x dataset cells plus a separated median-over-datasets column."""
    matrix = frame.pivot_table(index="provider", columns="dataset_id", values="value", aggfunc="mean").reindex(
        index=names, columns=datasets).to_numpy(float)
    median = np.asarray([np.median(row[np.isfinite(row)]) if np.isfinite(row).any() else np.nan
                         for row in matrix])[:, None]
    gap = np.full((len(names), 1), np.nan)
    image = annotated_map(ax, np.hstack([matrix, gap, median]), cmap=cmap, norm=norm, fmt=fmt)
    dataset_columns(ax, [*labels, "", "Median"], [*tasks, "regression", "regression"], rules=False)
    ax.get_xticklabels()[-1].set_color(style.TEXT_COLOR)
    ax.get_xticklabels()[-1].set_fontweight("semibold")
    for k in range(1, len(tasks)):
        if tasks[k] != tasks[k - 1]:
            ax.axvline(k - 0.5, color="white", lw=2.0)
    return image


def standalone_quality_map(scores, order=None):
    """Stand-alone ROC-AUC (classification) and Spearman rho (regression) per model and dataset."""
    scored = scores[scores.status.eq("descriptive")]
    families = [("classification", scored[scored.metric.isin(CLASSIFICATION_METRICS.values())]),
                ("regression", scored[scored.metric.eq(REGRESSION_METRIC)])]
    families = [(f, frame) for f, frame in families if not frame.empty]
    if not families:
        return
    names = [p for p in (order or _models(scored.provider)) if p in set(scored.provider)]
    widths = [frame.dataset_id.nunique() + 2 for _, frame in families]
    fig, axes = plt.subplots(1, len(families), figsize=(style.WIDTH_FULL, style.MAX_HEIGHT), sharey=True,
                             gridspec_kw={"width_ratios": widths}, squeeze=False)
    axes = axes[0]
    for ax, (family, frame) in zip(axes, families, strict=True):
        datasets, tasks, catalog = _ordered_datasets(frame.dataset_id.unique())
        if family == "classification":
            cmap, norm = style.A_AUC_CMAP, Normalize(0.5, 1)
            title, ticks = "Classification  ·  ROC AUC", [0.5, 0.75, 1]
        else:
            cmap, norm = style.A_RHO_CMAP, TwoSlopeNorm(0, -1, 1)
            title, ticks = "Regression  ·  Spearman ρ", [-1, 0, 1]
        image = _map_with_median(ax, frame, datasets, tasks, [catalog[d] for d in datasets], names,
                                 cmap=cmap, norm=norm, fmt=compact)
        ax.set_title(title, fontsize=9)
        bar = fig.colorbar(image, ax=ax, orientation="horizontal", location="top", shrink=0.82, aspect=25, pad=0.01,
                           extend="min" if family == "classification" else "neither")
        bar.set_ticks(ticks)
        bar.ax.tick_params(labelsize=8)
        bar.outline.set_visible(False)
    model_ticks(axes[0], names)
    axes[0].set_ylim(len(names) - 0.5, -0.5)
    fig.suptitle(REFERENCE_LABEL, x=.01, ha="left", fontsize=8, color=style.TOTAL_COLOR)
    yield fig, "standalone_quality_map", (
        "Each model reads the combined text fields. We score its answers against known outcomes on rows with "
        "text. Classification uses binary or macro one-vs-rest ROC AUC. Values below chance (0.50) share "
        "the lightest shade. Regression uses the Spearman correlation between expected evidence level and "
        "outcome. Each panel gives a separate median over datasets."
    )


def calibration_map(overconfidence, scores=None, order=None):
    """Mean top-label confidence minus accuracy per model and classification dataset."""
    if overconfidence.empty:
        return
    names = [p for p in (order or _models(overconfidence.provider)) if p in set(overconfidence.provider)]
    datasets, tasks, catalog = _ordered_datasets(overconfidence.dataset_id.unique())
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, style.MAX_HEIGHT))
    bound = max(25, np.ceil(np.nanmax(np.abs(overconfidence.value)) * 4) * 25)
    gaps = overconfidence.assign(value=100 * overconfidence.value)
    image = _map_with_median(ax, gaps, datasets, tasks, [catalog[d] for d in datasets], names,
                             cmap=style.A_CALIBRATION_CMAP, norm=TwoSlopeNorm(0, -bound, bound),
                             fmt=lambda v: f"{v:+.0f}" if abs(v) > .5 else "0")
    model_ticks(ax, names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    bar = fig.colorbar(image, ax=ax, shrink=0.65, pad=0.02)
    bar.set_label("Gap in percentage points")
    bar.ax.tick_params(labelsize=8)
    fig.suptitle(REFERENCE_LABEL, x=.01, ha="left", fontsize=8, color=style.TOTAL_COLOR)
    ax.set_title("Does confidence exceed accuracy?   ·   Joint classification answers")
    yield fig, "calibration_map", (
        "Each cell gives mean confidence in the top class minus accuracy on the same rows in percentage points. "
        "Positive values (red) indicate overconfidence and negative values (blue) indicate underconfidence. "
        "An exact tie shares credit. The final column is the median dataset gap per model. "
        "Opposing errors can cancel, so the next plot also checks individual confidence bins."
    )


#: A reliability bin enters the median curve only when this many models populate it.
RELIABILITY_MIN_MODELS = 3
HIGHLIGHT_LIMIT = 3


def reliability_figure(reliability, highlight=()):
    """Top-label reliability per classification dataset: median over models, interquartile band.

    Optional highlighted models use distinct colours in order of selection.
    """
    if reliability.empty:
        return
    highlight = tuple(highlight)
    if len(highlight) > HIGHLIGHT_LIMIT:
        raise ValueError(f"At most {HIGHLIGHT_LIMIT} highlighted models")
    datasets, _, names = _ordered_datasets(reliability.dataset_id.unique())
    columns = 3
    rows = int(np.ceil(len(datasets) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 0.75 + 1.4 * rows)),
                             sharex=True, sharey=True, squeeze=False)
    models = reliability.provider.nunique()
    for ax, dataset in zip(axes.flat, datasets):
        frame = reliability[reliability.dataset_id.eq(dataset) & reliability["count"].gt(0)].copy()
        frame["centre"] = (frame.lower + frame.upper) / 2
        ax.plot([0, 1], [0, 1], color=style.WINDOW_COLOR, lw=0.8, ls=":")
        bins = frame.groupby("centre").accuracy.agg(
            models="count", median="median", q1=lambda v: v.quantile(0.25), q3=lambda v: v.quantile(0.75))
        bins = bins[bins.models >= RELIABILITY_MIN_MODELS].reset_index()
        ax.fill_between(bins.centre, bins.q1, bins.q3, color=DOT_COLOR, alpha=0.3, linewidth=0)
        ax.plot(bins.centre, bins["median"], color=style.MEDIAN_COLOR, lw=1.2, marker="o", ms=2)
        for idx, provider in enumerate(highlight):
            curve = frame[frame.provider.eq(provider)].sort_values("bin")
            ax.plot(curve.centre, curve.accuracy, lw=0.9, marker="o", ms=1.8,
                    color=style.METHOD_COLORS[idx])
        ax.set_title(names[dataset], loc="left", fontsize=8.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=7)
        layout.light_grid(ax, axis="both")
    for ax in axes.flat[len(datasets):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        if ax.get_visible():
            ax.set_xlabel("Confidence (bin centre)", fontsize=7.5)
    fig.supylabel("Share correct", fontsize=8)
    fig.suptitle(REFERENCE_LABEL + "\nHow often is the top answer correct at each confidence level?",
                 x=.01, ha="left", fontsize=9)
    handles = [Line2D([], [], color=style.MEDIAN_COLOR, lw=1.2, marker="o", ms=2, label="Median over models"),
               Patch(color=DOT_COLOR, alpha=0.3, label="Interquartile range over models")]
    handles += [Line2D([], [], color=style.METHOD_COLORS[idx], lw=0.9, label=short(p))
                for idx, p in enumerate(highlight)]
    fig.legend(handles=handles, loc="outside lower center", ncol=min(3, len(handles)), frameon=False, fontsize=7.5)
    shown = (" Highlighted: " + ", ".join(short(p) for p in highlight)
             + " (own line at the same bin centres)." if highlight else "")
    yield fig, "standalone_reliability", (
        f"Rows are grouped by confidence in ten bins for each of {models} models. Within a bin the line "
        f"shows median accuracy over models and the band spans the middle 50%. At least {RELIABILITY_MIN_MODELS} "
        "models must have observations in a bin. Points lie at bin centres. Below the diagonal the observed "
        "accuracy falls short of that centre. The diagonal marks a one-to-one relationship." + shown
    )


def direct_score_figures(scores, reliability=None, highlight=(), order=None):
    """Quality map, calibration map (from the reliability bins) and reliability diagrams."""
    from decisionlift.evaluations.A.group_a import overconfidence_by_dataset

    yield from standalone_quality_map(scores, order)
    if reliability is not None and not reliability.empty:
        yield from calibration_map(overconfidence_by_dataset(reliability), scores, order)
        yield from reliability_figure(reliability, highlight)
