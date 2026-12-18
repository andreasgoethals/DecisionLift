"""Compare answer quality with confidence and agreement in the same model cohort."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from decisionlift.evaluations.A.synthesis import model_correlation
from decisionlift.reporting import layout, style
from study.notebook_views.decision_diagnostics import short

PANELS = {
    "mean_top_probability": ("Confidence", "Top answer probability"),
    "consensus_agreement": ("Agreement with peers", "Same answer as other models"),
}


def decision_model_map(table):
    """Show direct evidence for two plausible proxies. Label only the quality extremes."""
    if table.empty:
        return
    y = "quality_percentile" if "quality_percentile" in table else "classification_auc"
    shown = [k for k in PANELS if k in table and len(table.dropna(subset=[k, y])) >= 3]
    if not shown:
        return
    fig, grid = plt.subplots(1, len(shown), sharey=True, squeeze=False, figsize=style.COMPACT_FLOW_SIZE)
    fig.suptitle("Do confident models or models that agree with peers rank higher?", x=.01, ha="left")
    for ax, x in zip(grid[0], shown, strict=True):
        rows = table.dropna(subset=[x, y]).sort_values(y, kind="stable")
        ax.scatter(rows[x], rows[y], s=34, color=style.A2_DIAGNOSTIC_COLORS[0], alpha=.82,
                   edgecolor=style.BACKGROUND_COLOR, linewidth=.55, zorder=3)
        rho, low, high, n = model_correlation(rows, x, y)
        interval = f"  [{low:.2f}, {high:.2f}]" if np.isfinite(low) else ""
        association = f"ρ = {rho:+.2f}" if np.isfinite(rho) else "ρ undefined"
        title, xlabel = PANELS[x]
        ax.set_title(f"{title}\n{association}{interval}   ·   {n} models", fontsize=8.5)
        ax.set_xlabel(xlabel)
        layout.light_grid(ax, axis="both")
        xmin, xmax = rows[x].min(), rows[x].max()
        pad = max(.025, .09 * (xmax - xmin))
        ax.set_xlim(xmin - pad, xmax + pad)
        ax.set_ylim(-.12, 1.12)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.locator_params(axis="x", nbins=4)
        for i, offset in ((0, -8), (-1, 8)):
            row = rows.iloc[i]
            if (rows[y] == row[y]).sum() != 1:
                continue
            ha = "left" if row[x] <= (xmin + xmax) / 2 else "right"
            ax.annotate(short(row.provider), xy=(row[x], row[y]), xytext=(0, offset), textcoords="offset points",
                        ha=ha, va="center", color=style.MEDIAN_COLOR, fontsize=7.5)
    ylabel = "Mean quality percentile" if y == "quality_percentile" else "Median classification AUC"
    grid[0, 0].set_ylabel(ylabel)
    yield fig, "decision_model_map", (
        f"Each point is a model. {ylabel} is compared with the median across datasets of the mean probability "
        "of the top answer and the frequency of matching the top answer of the other models’ average distribution. "
        "Labels identify unique extremes on the vertical axis. Each panel reports Spearman ρ and, where available, "
        "a descriptive 95% interval obtained by resampling models."
    )
