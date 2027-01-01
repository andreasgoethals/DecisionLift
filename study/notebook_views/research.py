"""Paper-story figures from measured receipts and the actual experiment plan."""

from __future__ import annotations

from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np

from decisionlift.reporting import layout, style
from study.notebook_views.decision_comparison import LABELS

VARIANTS = {
    "paraphrase": "Paraphrase",
    "irrelevant_context": "Unrelated context",
    "embedded_instruction": "Inserted instruction",
    "option_order": "Reversed options",
}


def _profile(ax, values, position, color):
    q05, q25, q50, q75, q95 = np.nanpercentile(values, [5, 25, 50, 75, 95])
    ax.hlines(position, q05, q95, color=color, linewidth=0.9)
    ax.add_patch(plt.Rectangle((q25, position - 0.3), q75 - q25, 0.6, facecolor=color,
                               alpha=0.25, edgecolor=color, linewidth=0.8))
    ax.vlines(q50, position - 0.3, position + 0.3, color=color, linewidth=1.6)


TASK_FEATURES = {
    "binary_classification": ((0, 1), "p(positive class)"),
    "multiclass_classification": ((0, 1), "normalized entropy\n(0 = all mass on one class)"),
    "regression": ((-4, 4), "expected direction\n(−4 lower … +4 higher)"),
}


def pilot_output_figures(shared):
    """Each model's main feature on identical inputs: does a model separate texts at all?"""
    if shared.empty:
        return
    providers = shared.attrs.get("providers") or [p for p in LABELS if p in set(shared.provider)]
    tasks = [t for t in layout.TASK_ORDER if t in set(shared.task_type)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(style.WIDTH_FULL, 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(0)
    for ax, task in zip(axes, tasks):
        part = shared[shared.task_type.eq(task)]
        for i, provider in enumerate(providers):
            values = part.loc[part.provider.eq(provider), "value"].to_numpy(float)
            color = style.DECISION_COLORS[provider]
            ax.scatter(values, i + rng.uniform(-0.22, 0.22, len(values)), s=3, color=color,
                       alpha=0.35, linewidths=0, zorder=1)
            _profile(ax, values, i, color)
        limits, label = TASK_FEATURES[task]
        pad = 0.03 * (limits[1] - limits[0])
        ax.set_xlim(limits[0] - pad, limits[1] + pad)
        if task == "regression":
            ax.axvline(0, color=style.GRID_COLOR, linewidth=1)
        ax.set_xlabel(label, fontsize=7)
        ax.set_title(f"{layout.TASK_LABELS[task]} · {part.input.nunique()} inputs", fontsize=8,
                     color=style.TASK_COLORS[task])
        layout.light_grid(ax)
    axes[0].set_yticks(range(len(providers)), [LABELS[p] for p in providers], fontsize=7)
    axes[0].set_ylim(len(providers) - 0.5, -0.5)
    axes[0].tick_params(axis="y", length=0)
    for tick, provider in zip(axes[0].get_yticklabels(), providers):
        tick.set_color(style.DECISION_COLORS[provider])
    yield fig, "decision_output_profiles", (
        "Main decision feature returned by each model for the same label-blind Experiment 0 pilot inputs "
        "(identical semantic requests across selected models at their pinned versions; per-column "
        "and joint requests from all 18 datasets). Boxes span p25–p75 with the median; lines span "
        "p5–p95; points are individual inputs. A narrow profile means a model returns similar "
        "values whatever the text; differences in location reflect each model's own framing and "
        "calibration. No target value is read."
    )


def prompt_sensitivity_figures(table):
    """One row: distribution change per task, then the regression direction change."""
    if table.empty:
        return
    from matplotlib.lines import Line2D

    from decisionlift.api import load_catalog

    names = {entry["id"]: entry["name"] for entry in load_catalog()["datasets"]}
    tasks = {"BIN_": "binary_classification", "MUL_": "multiclass_classification",
             "REG_": "regression"}
    for (provider, identity), frame in table.groupby(["provider", "source_sha256"], sort=False):
        datasets = frame.dataset_id.drop_duplicates().tolist()
        fig, axes = plt.subplots(1, len(datasets) + 1, figsize=(style.WIDTH_FULL, 2.3),
                                 sharey=True)
        rows = list(VARIANTS)
        for ax, dataset in zip(axes, datasets):
            part = frame[frame.dataset_id.eq(dataset) & frame.variant.ne("base")]
            task = tasks[dataset[:4]]
            positions = [rows.index(v) for v in part.variant]
            ax.hlines(positions, 0, part.total_variation_from_base, color=style.GRID_COLOR,
                      linewidth=2)
            for pos, row in zip(positions, part.itertuples()):
                ax.scatter(row.total_variation_from_base, pos, s=24, zorder=3,
                           marker="o" if row.same_top_option else "X",
                           color=style.TASK_COLORS[task])
            for pos, variant in enumerate(rows):
                if variant not in set(part.variant):
                    ax.text(0.03, pos, "n/a", fontsize=7, color=style.REMOVED_COLOR,
                            va="center")
            ax.set(xlim=(-0.03, 1.03), xlabel="Total variation")
            ax.set_title(f"{fill(names.get(dataset, dataset), 22)}", fontsize=8,
                         color=style.TASK_COLORS[task])
            layout.light_grid(ax)
        ax = axes[-1]
        regression = frame[frame.expected_direction_change.notna() & frame.variant.ne("base")]
        positions = [rows.index(v) for v in regression.variant]
        ax.axvline(0, color=style.GRID_COLOR)
        ax.hlines(positions, 0, regression.expected_direction_change, color=style.GRID_COLOR,
                  linewidth=2)
        ax.scatter(regression.expected_direction_change, positions, s=24, zorder=3,
                   color=style.TASK_COLORS["regression"])
        bound = max(0.1, float(regression.expected_direction_change.abs().max()) * 1.3)
        ax.set(xlim=(-bound, bound), xlabel="Δ expected direction")
        ax.set_title("Regression direction", fontsize=8, color=style.TASK_COLORS["regression"])
        layout.light_grid(ax)
        axes[0].set_yticks(range(len(rows)), list(VARIANTS.values()), fontsize=7)
        axes[0].set_ylim(len(rows) - 0.5, -0.5)
        axes[0].tick_params(axis="y", length=0)
        handles = [Line2D([], [], linestyle="none", marker="o", markersize=4,
                          color=style.MEDIAN_COLOR, label="Same top option"),
                   Line2D([], [], linestyle="none", marker="X", markersize=5,
                          color=style.MEDIAN_COLOR, label="Changed top option")]
        fig.legend(handles=handles, loc="outside upper center", ncols=2, fontsize=7,
                   frameon=False)
        yield fig, f"prompt_sensitivity_{provider}_{identity[:8]}", (
            f"{LABELS[provider]} outputs on one deterministically selected real input per task, "
            f"recorded {str(frame.created_utc.iloc[0])[:10]}, under four interventions that should "
            "not change the answer. Total variation compares the aligned probability vector with "
            "the unmodified request (0 identical, 1 disjoint); option reversal applies only to "
            "multiclass and is mapped back to semantic classes. The right panel gives the change "
            "in regression expected direction (rubric units). Selected probes are not a population "
            f"estimate; receipt SHA-256 {identity[:12]}."
        )
