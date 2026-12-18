"""A0 figure: can each decision model reproduce its archived original probabilities?

One row per model: the largest absolute probability difference between the saved extraction
and a fresh singleton replay of the same original requests, and, for the models diagnosed
further, the difference after restoring the archived extraction batch and between two identical
singleton calls; a vertical line marks the registered numerical tolerance.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from decisionlift.reporting import layout, style
from study.notebook_views.decision_diagnostics import model_ticks, row_guides

SERIES = (("singleton_gap_pp", "Fresh singleton replay", "o", style.MEDIAN_COLOR, True),
          ("batch_gap_pp", "Archived batch restored", "D", style.A2_DIAGNOSTIC_COLORS[0], False),
          ("repeat_gap_pp", "Two identical singleton calls", "x", style.A2_DIAGNOSTIC_COLORS[2], True))


def replay_parity_figure(gaps, tolerance_pp: float):
    """``gaps`` is `group_a.a0_replay_gaps`; ``tolerance_pp`` the registered tolerance in pp."""
    if gaps.empty:
        return
    gaps = gaps.sort_values(["singleton_gap_pp", "provider"], ascending=[False, True]).reset_index(drop=True)
    names = gaps.provider.tolist()
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.25 + 0.2 * len(names))))
    fig.suptitle("Can the model reproduce its archived answers?", x=.01, ha="left")
    row_guides(ax, len(names))
    y = np.arange(len(names))
    offsets = {"singleton_gap_pp": -0.2, "batch_gap_pp": 0.0, "repeat_gap_pp": 0.2}
    for column, label, marker, color, filled in SERIES:
        values = gaps[column].to_numpy(float)
        shown = np.isfinite(values)
        paint = {"color": color} if marker == "x" else {"facecolors": color if filled else "white",
                                                        "edgecolors": color}
        ax.scatter(values[shown], y[shown] + offsets[column], s=20, marker=marker, linewidths=1.0, zorder=3,
                   label=label, **paint)
    ax.axvline(tolerance_pp, color=style.A_TOLERANCE_COLOR, lw=0.9, ls="--", zorder=1)
    top = max(tolerance_pp, float(np.nanmax(gaps[[c for c, *_ in SERIES]].to_numpy(float))), .01)
    ax.set_xlim(-.03 * top, top * 1.06)
    ax.text(tolerance_pp, -.85, f" {tolerance_pp:g} pp", color=style.A_TOLERANCE_COLOR, fontsize=8,
            va="bottom", ha="left" if tolerance_pp < top / 2 else "right")
    for x, name in [(1.025, "Alone"), (1.19, "Batch")]:
        ax.text(x, -.85, name, ha="left", va="bottom", fontsize=8, fontweight="semibold",
                transform=ax.get_yaxis_transform())
    for i, row in gaps.iterrows():
        for x, value in [(1.025, row.exact), (1.19, row.batch_exact)]:
            text = f"{int(value)}/{int(row.requests)}" if np.isfinite(value) else "—"
            ax.text(x, i, text, ha="left", va="center", fontsize=8, color=style.QUANTITY_COLOR,
                    transform=ax.get_yaxis_transform())
    model_ticks(ax, names)
    ax.set_ylim(len(names) - 0.5, -1.0)
    ax.set_xlabel("Largest absolute probability difference (percentage points)")
    layout.light_grid(ax)
    handles = [Line2D([], [], ls="none", marker=m, ms=5, mfc=c if f else "white", mec=c, color=c, label=label)
               for _, label, m, c, f in SERIES]
    handles.append(Line2D([], [], color=style.A_TOLERANCE_COLOR, ls="--", lw=0.9, label="Registered tolerance"))
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    datasets = int(gaps.datasets.max())
    yield fig, "replay_parity", (
        f"For each of {len(names)} models, we replay the original requests across {datasets} pilot datasets. "
        "Circles compare a fresh answer to the archived answer. For models with further checks, diamonds "
        "show the gap after restoring the original batch and crosses compare two identical singleton calls. "
        "The dashed line marks tolerance. Counts give exact matches to the archive when called alone and in "
        "the original batch. A dash means no additional check."
    )
