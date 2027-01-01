"""A3 compares decision-model text similarities with a reference from frozen encoders."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from decisionlift.evaluations.A import group_a
from decisionlift.reporting import layout, style
from study.notebook_views.decision_diagnostics import dataset_rows, row_guides

METRICS = ("spearman", "neighbour_overlap")
TITLES = {"spearman": "All text pairs", "neighbour_overlap": "Nearest neighbours"}
METRIC_LABELS = {"spearman": "Distance rank correlation (ρ)", "neighbour_overlap": "Shared neighbours (%)"}
INK = style.A2_DIAGNOSTIC_COLORS[0]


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


def geometry_by_dataset(comparisons, references):
    """Summarise the model spread on each dataset alongside the average encoder-pair agreement."""
    from study.notebook_views.study import _ordered_datasets

    if comparisons.empty:
        return
    datasets, tasks, catalog = _ordered_datasets(comparisons.dataset.unique())
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=style.SYNTH_DATASET_SIZE)
    for ax, metric in zip(axes, METRICS, strict=True):
        models, encoders = group_a.geometry_dataset_context(comparisons, references, metric)
        row_guides(ax, len(datasets))
        stats = models.groupby("dataset").value.agg(["min", "median", "max"]).reindex(datasets)
        null = models.groupby("dataset").reference.mean().reindex(datasets)
        y = np.arange(len(datasets))
        ax.hlines(y, stats["min"], stats["max"], color=style.ANSWER_COLOR, lw=1.1)
        ax.scatter(stats["median"], y, color=style.ANSWER_COLOR, s=20, edgecolors=style.BACKGROUND_COLOR, linewidth=.45, zorder=3)
        ax.scatter(null, y, marker="|", s=55, linewidth=1.2, color=style.TOTAL_COLOR, zorder=4)
        other = encoders.set_index("dataset").value.reindex(datasets)
        ax.scatter(other, y, marker="D", s=18, linewidth=0, color=style.FROZEN_COLOR, zorder=3)
        _scale(ax, metric, np.concatenate([models[["value", "reference"]].to_numpy(float).ravel(),
                                          other.to_numpy(float)]))
        layout.task_rules(ax, tasks)
    dataset_rows(axes[0], [catalog[d] for d in datasets], tasks)
    fig.legend(handles=[
        Line2D([], [], marker="|", ls="", color=style.TOTAL_COLOR, ms=7, label="Chance"),
        Line2D([], [], marker="o", color=style.ANSWER_COLOR, ms=4, label="Answers against embeddings"),
        Line2D([], [], marker="D", ls="", color=style.FROZEN_COLOR, ms=4, label="Embeddings against each other"),
    ], loc="outside lower center", ncol=3, fontsize=7.5)
    yield fig, "geometry_by_dataset", (
        "Agreement between two representations of the same texts, measured by the rank correlation of all "
        "pairwise distances (left) and the share of common nearest neighbours (right). Each model’s similarity to the encoders is averaged across text fields and then encoders. "
        "Dots and horizontal lines show the median and full range of these similarities across models. "
        "Diamonds give the mean similarity between pairs of frozen encoders. "
        "Vertical ticks show the mean permutation reference for distance ranks or chance overlap for neighbours."
    )
