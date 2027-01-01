"""A cross-test behaviour profile and the associations that matter for interpreting it."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle

from decisionlift.evaluations.A import synthesis as synth
from decisionlift.reporting import style
from study.notebook_views.decision_diagnostics import (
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
    labels = {"A1": "Agreement with outcomes", "A2": "Presentation and meaning" if has_reversal else "Presentation",
              "A3": "Embeddings"}
    for i, (phase, start) in enumerate(groups):
        end = groups[i + 1][1] if i + 1 < len(groups) else len(keys)
        if start:
            ax.axvline(start - .5, color=style.BACKGROUND_COLOR, lw=3, zorder=4)
        head = labels[phase]
        ax.annotate(head, xy=((start + end - 1) / 2, 1), xycoords=ax.get_xaxis_transform(),
                    xytext=(0, 25), textcoords="offset points", ha="center", va="center",
                    fontsize=8.5, fontweight="bold")
    fig.legend(handles=[
        Patch(facecolor=cmap(.78), label="Better position in column"),
        Patch(facecolor=cmap(.22), label="Worse position in column"),
        Patch(facecolor=style.ROW_BAND, label="Descriptive only"),
    ], loc="outside lower center", ncol=3, fontsize=7.5)
    note = (" Reversal columns give the mean testable share and the conditional meaning score across "
            "eligible datasets. Counts replace partial scores and report coverage." if has_reversal else "")
    yield fig, "model_fingerprint", (
        "Rows follow the mean within-dataset percentile for discrimination. The first block reports median "
        "classification AUC, regression rank correlation and classification calibration error. The second block shows "
        f"mean total variation above unchanged repeats for joint requests.{note} The last column compares the ranking of text "
        "distances from individual fields with those from frozen encoders. Arrows mark the preferred direction. "
        "Shading compares positions within a column. Values retain their original units."
    )
