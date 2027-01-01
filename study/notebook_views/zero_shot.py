"""A1 compares stored probabilities with observed outcomes before any downstream fit."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D

from decisionlift.evaluations.A.zero_shot import (
    CLASSIFICATION_METRICS,
    REGRESSION_METRIC,
)
from decisionlift.reporting import layout, style
from study import sentiment_audit
from study.notebook_views.decision_diagnostics import (
    _models,
    annotated_map,
    compact,
    dataset_columns,
    model_ticks,
    short,
)
from study.notebook_views.study import _ordered_datasets


def _source_note(frame):
    if frame.dataset_id.eq(sentiment_audit.DATASET).any():
        return (" Product Sentiment uses the published labels. Two class names appear reversed "
                "relative to earlier annotations.")
    return ""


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
    ax.get_xticklabels()[-1].set_fontweight("bold")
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
    yield fig, "standalone_quality_map", (
        "Each model answers one joint request over all text fields. We score its answers directly against known outcomes on rows with "
        "text. Classification uses binary or macro one-vs-rest ROC AUC. Values below chance (0.50) share "
        "the lightest shade. Regression uses the Spearman correlation between expected evidence level and "
        "outcome. Each panel gives a separate median over datasets." + _source_note(scored)
    )


#: A reliability bin enters the median curve only when this many models populate it.
RELIABILITY_MIN_MODELS = 3
RELIABILITY_MIN_ROWS = 20
HIGHLIGHT_LIMIT = 3


def reliability_figure(reliability, highlight=()):
    """Top-label reliability per classification dataset: one line per model and their median.

    A model's bin needs `RELIABILITY_MIN_ROWS` rows. Highlighted models use distinct colours.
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
        frame = reliability[reliability.dataset_id.eq(dataset)
                            & reliability["count"].ge(RELIABILITY_MIN_ROWS)].copy()
        frame["centre"] = (frame.lower + frame.upper) / 2
        ax.plot([0, 1], [0, 1], color=style.WINDOW_COLOR, lw=0.8, ls=":")
        bins = frame.groupby("centre").accuracy.agg(
            models="count", median="median")
        bins = bins[bins.models >= RELIABILITY_MIN_MODELS].reset_index()
        for _, curve in frame.sort_values("bin").groupby("provider"):
            ax.plot(curve.centre, curve.accuracy, color=style.DECISION_POOL_COLOR, lw=0.7, zorder=1)
        ax.plot(bins.centre, bins["median"], color=style.MEDIAN_COLOR, lw=1.6, marker="o", ms=2.5, zorder=3)
        for idx, provider in enumerate(highlight):
            curve = frame[frame.provider.eq(provider)].sort_values("bin")
            ax.plot(curve.centre, curve.accuracy, lw=1.2, marker="o", ms=1.8, zorder=2,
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
            ax.set_xlabel("Probability of the top answer", fontsize=7.5)
    fig.supylabel("Share correct", fontsize=8)
    handles = [Line2D([], [], color=style.MEDIAN_COLOR, lw=1.2, marker="o", ms=2, label="Median over models"),
               Line2D([], [], color=style.DECISION_POOL_COLOR, lw=0.7, label="One decision model"),
               Line2D([], [], color=style.WINDOW_COLOR, lw=0.8, ls=":", label="Perfect calibration")]
    handles += [Line2D([], [], color=style.METHOD_COLORS[idx], lw=0.9, label=short(p))
                for idx, p in enumerate(highlight)]
    fig.legend(handles=handles, loc="outside lower center", ncol=min(5, len(handles)), frameon=False, fontsize=7.5)
    shown = (" Highlighted: " + ", ".join(short(p) for p in highlight)
             + " (own line at the same bin centres)." if highlight else "")
    yield fig, "standalone_reliability", (
        "Rows of each classification dataset are grouped into ten bins by the probability of the most likely "
        f"answer to the joint request. Thin lines show the share correct for each of {models} decision models "
        f"in bins with at least {RELIABILITY_MIN_ROWS} rows. The dark line gives the median where at least "
        f"{RELIABILITY_MIN_MODELS} models have such a bin. Points lie at bin centres. Below the dotted "
        "diagonal the answers are overconfident." + shown + _source_note(reliability)
    )


def direct_score_figures(scores, reliability=None, highlight=(), order=None):
    """How well the answers separate outcomes, and whether their probabilities match accuracy."""
    yield from standalone_quality_map(scores, order)
    if reliability is not None and not reliability.empty:
        yield from reliability_figure(reliability, highlight)
