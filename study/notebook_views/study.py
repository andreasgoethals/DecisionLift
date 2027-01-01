"""Print-width coverage, native references and cost views for separate experiments."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from decisionlift.api import load_catalog, semantics_catalog
from decisionlift.reporting import layout, style


def _names():
    return {r["id"]: r["name"] for r in load_catalog()["datasets"]}


def _ordered_datasets(dataset_ids):
    """Catalog datasets in the project-wide task order, restricted to those present."""
    semantics = semantics_catalog()["datasets"]
    names = _names()
    present = set(dataset_ids)
    rows = [(d, semantics[d]["task_type"]) for d in names if d in present]
    rank = {t: i for i, t in enumerate(layout.TASK_ORDER)}
    rows.sort(key=lambda r: rank[r[1]])
    return [d for d, _ in rows], [t for _, t in rows], names


def coverage_figures(table, title, *, feature_inventory=False):
    if table.empty or not table.completed.gt(0).any():
        # A page of identical 0/N cells adds no information to the coverage table.
        return
    datasets, tasks, names = _ordered_datasets(table.dataset_id)
    models = list(dict.fromkeys(table.model_id))
    fraction = np.full((len(datasets), len(models)), np.nan)
    labels = {}
    for row in table.itertuples():
        if row.dataset_id in datasets:
            i, j = datasets.index(row.dataset_id), models.index(row.model_id)
            fraction[i, j] = row.completed / row.planned if row.planned else np.nan
            labels[i, j] = f"{row.completed:g}/{row.planned:g}"
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.1 + 0.2 * len(datasets))))
    image = ax.imshow(fraction, vmin=0, vmax=1, cmap=style.OVERVIEW_CMAP, aspect="auto")
    for (i, j), label in labels.items():
        ax.text(j, i, label, ha="center", va="center", fontsize=7,
                color="white" if fraction[i, j] > 0.6 else style.TEXT_COLOR)
    layout.dataset_axis(ax, [names.get(d, d) for d in datasets], tasks, fontsize=7)
    names_by_model = style.DECISION_SHORT if feature_inventory else style.PREDICTOR_LABELS
    ax.set_xticks(range(len(models)), [names_by_model.get(m, m) for m in models],
                  fontsize=7, rotation=40 if len(models) > 6 else 0,
                  ha="left" if len(models) > 6 else "center")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if feature_inventory:
        label = "Share of representation types present"
        detail = (
            "Each cell counts saved manifest types out of the two planned for a dataset and "
            "extractor (joint and separate text). This local inventory precedes B0 validation."
        )
    else:
        label = "Share of configurations complete"
        detail = (
            "Cells count complete over planned configurations per dataset and predictor. "
            "A configuration requires five defined outer folds of its headline metric. "
            "Zero indicates absence of qualifying saved evidence."
        )
    fig.colorbar(image, ax=ax, label=label, shrink=0.7)
    yield fig, "coverage", f"{title}. {detail}"


def burden_figures(table):
    """Representation width against fit time, one small panel per predictor."""
    if table.empty or "seconds.fit" not in table or "columns.representation" not in table:
        return
    table = table.dropna(subset=["seconds.fit", "columns.representation"])
    table = table[table["columns.representation"].gt(0) & table["seconds.fit"].ge(0)]
    log_time = table["seconds.fit"].gt(0).all()
    models = [m for m in style.PREDICTOR_LABELS if m in set(table.model_id)]
    if not models:
        return
    columns = 3
    rows = int(np.ceil(len(models) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.9 * rows + 0.5)),
                             squeeze=False, sharex=True, sharey=True)
    for ax, model in zip(axes.flat, models):
        group = table[table.model_id.eq(model)]
        for phase, part in group.groupby("phase"):
            ax.scatter(part["columns.representation"], part["seconds.fit"], s=8, alpha=0.5,
                       linewidths=0, color=style.FAMILY_COLORS[phase])
        ax.set_xscale("log")
        if log_time:
            ax.set_yscale("log")
        ax.set_title(style.PREDICTOR_LABELS[model], fontsize=8)
        layout.light_grid(ax, axis="both")
    for ax in axes.flat[len(models):]:
        ax.set_axis_off()
    for ax in axes[-1]:
        ax.set_xlabel("input columns (log)", fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("fit time (s, log)" if log_time else "fit time (s)", fontsize=7)
    names = {"B1": "Decision features", "B2": "Frozen embedding",
             "B3": "Supervised TAR", "B4": "Native text", "B5": "Training size", "B6": "Column refits"}
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=4, color=c, label=names[p])
               for p, c in style.FAMILY_COLORS.items() if p in set(table.phase)]
    fig.legend(handles=handles, loc="outside upper center", ncols=min(3, len(handles)), fontsize=7,
               frameon=False)
    yield fig, "fit_burden", (
        "Mean outer-fold fit time against the number of input columns after representation and "
        "PCA (before predictor-specific category encoding), for every saved five-fold "
        "configuration; one point per dataset and recipe. Extraction cost is recorded separately "
        "and is not charged to each fit. Datasets and hardware remain identified in the tables."
    )
