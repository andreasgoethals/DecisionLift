"""A3 compares decision-model text similarities with a reference from frozen encoders."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from decisionlift.evaluations.A import group_a
from decisionlift.reporting import layout, style
from study.notebook_views.decision_diagnostics import _models, dataset_rows, model_ticks, row_guides

METRICS = ("spearman", "neighbour_overlap")
TITLES = {"spearman": "All text pairs", "neighbour_overlap": "Nearest neighbours"}
METRIC_LABELS = {"spearman": "Distance rank correlation (ρ)", "neighbour_overlap": "Shared neighbours (%)"}
INK = style.A2_DIAGNOSTIC_COLORS[0]


def geometry_order(comparisons):
    """Align the ordering with the equal-dataset, encoder-averaged measure in A synthesis."""
    from decisionlift.evaluations.A.synthesis import geometry_dataset_means

    values = geometry_dataset_means(comparisons)
    means = values.groupby("provider").spearman.mean().sort_values(ascending=False)
    return [*means.index, *[p for p in _models(comparisons.provider) if p not in means.index]]


def _scale(ax, metric, values):
    values = values[np.isfinite(values)]
    if len(values):
        margin = max(.01, np.ptp(values) * .05)
        ax.set_xlim(min(0., values.min()) - margin, values.max() + margin)
    ax.set_title(TITLES[metric])
    ax.set_xlabel(METRIC_LABELS[metric])
    if metric == "neighbour_overlap":
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.locator_params(axis="x", nbins=5)


def geometry_figures(comparisons, references, *, order=None, n_boot=group_a.N_BOOT):
    """Average encoders inside datasets before resampling entire datasets."""
    if comparisons.empty:
        return
    names = [p for p in (list(order) if order else geometry_order(comparisons)) if p in set(comparisons.provider)]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=style.SYNTH_MAP_SIZE)
    fig.suptitle("Do answers and embeddings group the same texts together?", x=.01, ha="left")
    for ax, metric in zip(axes, METRICS, strict=True):
        row_guides(ax, len(names))
        models, _ = group_a.geometry_dataset_context(comparisons, references, metric)
        estimates = group_a.summarize(models, ["provider"], "value", n_boot=n_boot).set_index("provider").reindex(names)
        pairs = group_a.encoder_reference_summary(references, metric)["mean"].dropna().to_numpy(float)
        if pairs.size:
            ax.axvspan(pairs.min(), pairs.max(), color=style.A_ENCODER_BAND, zorder=-1, lw=0)
            for estimate in pairs:
                ax.axvline(estimate, color=style.A_ENCODER_INK, lw=.9, zorder=1)
        y = np.arange(len(names))
        reference = models.groupby("provider").reference.mean().reindex(names)
        ax.scatter(reference, y, marker="|", color=style.TOTAL_COLOR, s=55, linewidth=1.1)
        ax.hlines(y, estimates.ci_low, estimates.ci_high, color=INK, lw=1.1)
        ax.scatter(estimates["mean"], y, color=INK, s=21, edgecolors=style.BACKGROUND_COLOR, linewidth=.45, zorder=3)
        _scale(ax, metric, np.concatenate([estimates[["ci_low", "ci_high", "mean"]].to_numpy(float).ravel(),
                                          pairs, reference.to_numpy(float)]))
    model_ticks(axes[0], names)
    fig.legend(handles=[
        Line2D([], [], marker="|", ls="", color=style.TOTAL_COLOR, ms=7, label="Chance"),
        Line2D([], [], marker="o", color=INK, ms=4, label="Answers vs encoders   ·   95% interval"),
        Patch(facecolor=style.A_ENCODER_BAND, edgecolor=style.A_ENCODER_INK, label="Encoder pairs"),
    ], loc="outside lower center", ncol=3, fontsize=7.5)
    yield fig, "global_and_local_geometry", (
        "The left panel compares how decision probabilities and frozen embeddings rank distances between "
        "text pairs. The right panel measures the overlap of their nearest neighbours. Points average fields "
        "and encoders within datasets, then weight datasets equally. Lines show 95% intervals from "
        f"{n_boot:,} dataset resamples. Vertical ticks mark the permutation or chance reference. "
        "Purple lines mark pairs of frozen encoders compared to each other on the same texts."
    )


def geometry_by_dataset(comparisons, references):
    """Summarise the model spread on each dataset alongside the average encoder-pair agreement."""
    from study.notebook_views.study import _ordered_datasets

    if comparisons.empty:
        return
    datasets, tasks, catalog = _ordered_datasets(comparisons.dataset.unique())
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=style.SYNTH_DATASET_SIZE)
    fig.suptitle("Which datasets show the most overlap with text embeddings?", x=.01, ha="left")
    for ax, metric in zip(axes, METRICS, strict=True):
        models, encoders = group_a.geometry_dataset_context(comparisons, references, metric)
        row_guides(ax, len(datasets))
        stats = models.groupby("dataset").value.agg(["min", "median", "max"]).reindex(datasets)
        null = models.groupby("dataset").reference.mean().reindex(datasets)
        y = np.arange(len(datasets))
        ax.hlines(y, stats["min"], stats["max"], color=INK, lw=1.1)
        ax.scatter(stats["median"], y, color=INK, s=20, edgecolors=style.BACKGROUND_COLOR, linewidth=.45, zorder=3)
        ax.scatter(null, y, marker="|", s=55, linewidth=1.2, color=style.TOTAL_COLOR, zorder=4)
        other = encoders.set_index("dataset").value.reindex(datasets)
        ax.scatter(other, y, marker="D", s=18, linewidth=0, color=style.A_ENCODER_INK, zorder=3)
        _scale(ax, metric, np.concatenate([models[["value", "reference"]].to_numpy(float).ravel(),
                                          other.to_numpy(float)]))
        layout.task_rules(ax, tasks)
    dataset_rows(axes[0], [catalog[d] for d in datasets], tasks)
    fig.legend(handles=[
        Line2D([], [], marker="|", ls="", color=style.TOTAL_COLOR, ms=7, label="Chance"),
        Line2D([], [], marker="o", color=INK, ms=4, label="Median and range across models"),
        Line2D([], [], marker="D", ls="", color=style.A_ENCODER_INK, ms=4, label="Mean across encoder pairs"),
    ], loc="outside lower center", ncol=3, fontsize=7.5)
    yield fig, "geometry_by_dataset", (
        "Each model’s similarity to the encoders is averaged across text fields and then encoders. "
        "Dots and horizontal lines show the median and full range of these similarities across models. "
        "Diamonds give the mean similarity between pairs of frozen encoders. "
        "Vertical ticks show the mean permutation reference for distance ranks or chance overlap for neighbours."
    )
