"""Study-audit figures: completeness, compute, spending, failures and run time (no outcomes).

Inputs are the tables of `study.study_audit`. Every function draws only what is
measured; callers print a waiting line instead of calling a function without data.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from decisionlift.reporting import layout, style
from study import notebook_views as paper
from study.notebook_views.study import _ordered_datasets

STATUS_COLORS = {
    "complete": style.EVIDENCE_MARKS["observed"], "observed": style.EVIDENCE_MARKS["observed"],
    "partial": style.EVIDENCE_MARKS["review"], "roster_gap": style.EVIDENCE_MARKS["review"],
    "missing": style.EVIDENCE_MARKS["failed"], "unknown": style.EVIDENCE_MARKS["unknown"],
    "waiting": style.EVIDENCE_MARKS["unknown"], "excluded": style.EVIDENCE_MARKS["not_applicable"],
}
STATUS_LABELS = {
    "observed": "complete artifact found locally", "partial": "requests recorded, no complete artifact",
    "unknown": "no local evidence", "complete": "complete (five defined folds)",
    "roster_gap": "decision models missing", "missing": "incomplete", "excluded": "not planned (by design)",
}
FAMILY_ORDER = ("structured only", "no text", "decision", "decision+frozen", "decision+TAR",
                "frozen", "classifier", "TAR", "column refit", "native", "native+decision")


def _families(frame):
    present = set(frame.family)
    unknown = present.difference(FAMILY_ORDER)
    if unknown:
        raise ValueError(f"Unmapped audit families: {sorted(map(str, unknown))}")
    return [f for f in FAMILY_ORDER if f in present]


def _status_image(codes, palette):
    return np.array([[to_rgb(palette[c]) for c in row] for row in codes])


def _legend(fig, statuses, *, ncols=3):
    handles = [Patch(facecolor=STATUS_COLORS[s], edgecolor=style.GRID_COLOR, label=STATUS_LABELS[s])
               for s in statuses]
    fig.legend(handles=handles, loc="outside lower center", ncols=ncols, fontsize=7, frameon=False)


def feature_store_figure(status):
    """Decision-feature store completeness: datasets x decision models, split per view."""
    datasets, tasks, names = _ordered_datasets(status.dataset_id)
    models = list(dict.fromkeys(status.provider))
    lookup = {(r.dataset_id, r.provider, r.view): r.status for r in status.itertuples()}
    codes = [[lookup.get((d, m, v), "unknown") for m in models for v in ("per_column", "joint")]
             for d in datasets]
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, 4.4))
    ax.imshow(_status_image(codes, STATUS_COLORS), aspect="auto", interpolation="nearest")
    for j in range(1, len(models)):
        ax.axvline(2 * j - 0.5, color=style.BACKGROUND_COLOR, linewidth=2.2)
    for j in range(len(models)):
        ax.axvline(2 * j + 0.5, color=style.GRID_COLOR, linewidth=0.4)
    for i in range(1, len(datasets)):
        ax.axhline(i - 0.5, color=style.GRID_COLOR, linewidth=0.4)
    layout.dataset_axis(ax, [names.get(d, d) for d in datasets], tasks, fontsize=7, separators=False)
    for position in range(1, len(tasks)):
        if tasks[position] != tasks[position - 1]:
            ax.axhline(position - 0.5, color=style.MEDIAN_COLOR, linewidth=0.8)
    ax.set_xticks([2 * j + 0.5 for j in range(len(models))],
                  [style.DECISION_SHORT.get(m, m) for m in models], rotation=45, ha="left", fontsize=7)
    for tick, model in zip(ax.get_xticklabels(), models):
        tick.set_color(style.DECISION_COLORS.get(model, style.TEXT_COLOR))
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    present = [s for s in ("observed", "partial", "unknown") if any(s in row for row in codes)]
    _legend(fig, present)
    counts = status.groupby("status").size()
    observed = int(counts.get("observed", 0))
    manifest_only = int(status.source.eq("compact manifest").sum())
    return fig, "feature_store_completeness", (
        f"Each cell covers one of {len(datasets)} datasets and one of {len(models)} decision models. "
        "Its left half represents per-column requests and its right half represents joint requests. "
        f"Of {len(status)} views, {observed} have a published feature block. Local stores contain "
        f"{observed - manifest_only} of these views. Publication records alone account for {manifest_only}. "
        + (f"Amber marks {int(counts['partial'])} Jev views with recorded requests and an incomplete "
           "feature block under the fixed allocation. " if "partial" in counts else "")
        + f"White marks {int(counts.get('unknown', 0))} views awaiting evidence."
    )


def completeness_figure(table, studies=None):
    """Per study and arm family: datasets x predictors, one sliver per predictor."""
    studies = [s for s in (studies or dict.fromkeys(table.study)) if s in set(table.study)]
    if not studies:
        return None
    datasets, tasks, names = _ordered_datasets(table.dataset_id)
    columns = []
    for study in studies:
        part = table[table.study.eq(study)]
        families = _families(part)
        columns += [(study, f) for f in families]
    predictors = [m for m in (*paper.MAIN_PREDICTORS, *style.NATIVE_COLORS) if m in set(table.model_id)]
    lookup = {(r.study, r.family, r.model_id, r.dataset_id): r.status for r in table.itertuples()}
    codes = []
    for d in datasets:
        row = []
        for study, family in columns:
            for m in predictors:
                row.append(lookup.get((study, family, m, d), "excluded"))
            row.append(None)  # gap between cells
        codes.append(row[:-1])
    palette = {**STATUS_COLORS, None: style.BACKGROUND_COLOR}
    width = len(predictors) + 1
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.6 + 0.17 * len(datasets))))
    ax.imshow(_status_image(codes, palette), aspect="auto", interpolation="nearest")
    layout.dataset_axis(ax, [names.get(d, d) for d in datasets], tasks, fontsize=7, separators=False)
    ax.set_xticks([k * width + (len(predictors) - 1) / 2 for k in range(len(columns))],
                  [f"{s} · {f}" for s, f in columns], rotation=45, ha="left", fontsize=7)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    present = [s for s in ("complete", "roster_gap", "missing", "excluded") if any(s in r for r in codes)]
    _legend(fig, present, ncols=4)
    order = ", ".join(style.PREDICTOR_LABELS.get(m, m) for m in predictors)
    return fig, "arm_completeness", (
        "Completeness of every planned benchmark arm in the verified result exports, per study and "
        "arm family (columns) and dataset (rows). Each cell holds one sliver per predictor, left to "
        f"right: {order}. Complete means every planned arm of the family has five defined outer folds "
        "of the headline metric; amber marks missing whole decision models (roster gap); white "
        "marks combinations not planned by design. Studies without an export are not drawn."
    )
