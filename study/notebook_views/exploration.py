"""Measured dataset overview and text diagnostics; no model inference."""

import matplotlib.pyplot as plt
import numpy as np

from decisionlift.reporting import layout, style


def dataset_overview(audit):
    """Counts follow exact request equality within each named text column."""
    table = audit.summary.copy()
    from decisionlift.api import load_config

    removed = set(load_config("feature_creation")["dataset_selection"]["exclude"])
    table["experiment_status"] = np.where(table.dataset_id.isin(removed), "REMOVED", "Included")
    n = table.per_column_nonempty_inputs.replace(0, np.nan)
    table["text_cells"] = table.rows * table.text_columns
    table["nonempty_text_cells"] = table.per_column_nonempty_inputs
    table["empty_text_cells"] = table.text_cells - table.nonempty_text_cells
    table["distinct_text_cells"] = table.per_column_unique_inputs
    table["distinct_text_pct"] = (100 * table.distinct_text_cells / n).fillna(0)
    table["mean_characters_per_nonempty_text"] = table.total_text_characters / n
    table["mean_tokens_per_nonempty_text"] = table.total_cell_text_tokens / n
    table["joint_empty_rows"] = table.rows - table.joint_nonempty_inputs
    table["combined_avoided_requests"] = (
        table.combined_nonempty_inputs - table.combined_unique_inputs
    )
    return table[
        [
            "dataset",
            "experiment_status",
            "task_type",
            "n_classes",
            "rows",
            "text_columns",
            "non_text_columns",
            "text_cells",
            "per_column_missing_or_empty_pct",
            "distinct_text_cells",
            "distinct_text_pct",
            "mean_tokens_per_nonempty_text",
            "joint_missing_or_empty_pct",
            "joint_unique_inputs",
            "joint_reuse_savings_pct",
            "combined_tokens_median",
            "combined_tokens_p95",
            "combined_tokens_max",
            "combined_unique_inputs",
            "combined_avoided_requests",
            "combined_reuse_savings_pct",
        ]
    ]


OVERVIEW_LABELS = {
    "dataset": "Dataset",
    "experiment_status": "Experiment status",
    "task_type": "Task",
    "n_classes": "Classes",
    "rows": "Rows",
    "text_columns": "Text columns",
    "non_text_columns": "Non-text columns",
    "text_cells": "All text cells",
    "nonempty_text_cells": "Nonempty text cells",
    "empty_text_cells": "Empty text cells",
    "per_column_missing_or_empty_pct": "Empty text cells (%)",
    "distinct_text_cells": "Distinct texts (within columns)",
    "distinct_text_pct": "Distinct / nonempty texts (%)",
    "per_column_repeated_inputs": "Per-column requests avoided",
    "per_column_reuse_savings_pct": "Per-column avoided (%)",
    "mean_characters_per_nonempty_text": "Mean characters / nonempty text",
    "mean_tokens_per_nonempty_text": "Mean tokens / nonempty text",
    "joint_nonempty_inputs": "Rows with text",
    "joint_empty_rows": "Rows without text",
    "joint_missing_or_empty_pct": "Rows without text (%)",
    "joint_unique_inputs": "Distinct joint texts",
    "joint_repeated_inputs": "Joint requests avoided",
    "joint_reuse_savings_pct": "Joint avoided (%)",
    "combined_tokens_median": "Joint tokens median",
    "combined_tokens_p95": "Joint tokens p95",
    "combined_tokens_max": "Joint tokens maximum",
    "combined_nonempty_inputs": "Nonempty slots (both modes)",
    "combined_unique_inputs": "Unique requests (both modes)",
    "combined_avoided_requests": "Requests avoided (both modes)",
    "combined_reuse_savings_pct": "Avoided (both modes, %)",
}


def audit_tables(audit):
    """The full column and target audit as long tables (one row per item) instead of indented
    per-dataset JSON: the same values in a fraction of the printed report. Task metadata are
    one compact JSON line per dataset (a string, so long class lists do not pad other rows)."""
    import json

    import pandas as pd

    names = dict(zip(audit.summary.dataset_id, audit.summary.dataset))
    metadata = "\n".join(json.dumps(audit.details[d]["task_metadata"], ensure_ascii=False, default=str)
                         for d in audit.summary.dataset_id)
    classes, regression, issues = [], [], []
    for d in audit.summary.dataset_id:
        target = audit.details[d]["target_audit_only"]
        for item in target.get("distribution", []):
            classes.append({"dataset": names[d], "kind": target.get("kind"), **item})
        if "statistics" in target:
            regression.append({"dataset": names[d], **target["statistics"]})
        other = {k: v for k, v in target.items() if k not in ("kind", "distribution", "statistics")}
        if other:
            issues.append({"dataset": names[d], "issue": "other target audit fields",
                           "detail": json.dumps(other, ensure_ascii=False, default=str)})
        for issue in audit.details[d]["issues"]:
            issues.append({"dataset": names[d], "issue": "audit issue",
                           "detail": json.dumps(issue, ensure_ascii=False, default=str)})
    return {
        "Task metadata (documented semantics only; one JSON line per dataset)": metadata,
        "Every feature: kind, missingness and cardinality": audit.columns,
        "Numeric feature statistics": audit.numeric.fillna("missing"),
        "Categorical feature statistics": audit.categorical.drop(columns="top_values", errors="ignore"),
        "Classification target distributions (audit only; never in a request)": pd.DataFrame(classes),
        "Regression target statistics (audit only; never in a request)": pd.DataFrame(regression),
        "Audit issues and other target fields": pd.DataFrame(issues, columns=["dataset", "issue", "detail"]),
    }


def _removed():
    from decisionlift.api import load_config

    return set(load_config("feature_creation")["dataset_selection"]["exclude"])


def text_field_profile(entries=None):
    """B6's label-free dataset covariates and the same quantities per text column.

    Loads every catalog dataset once (default: all 20 core datasets, including the two
    exclusions) and applies `moderators.dataset_covariates` and the fixed text-field taxonomy
    of `field_types.classify_text_column`, so this description uses exactly B6's moderator
    definitions. Targets are never read. Returns ``(datasets, columns)``.
    """
    import pandas as pd

    from decisionlift.api import load_catalog, load_dataset, text_value
    from decisionlift.datasets.support.field_types import classify_text_column
    from decisionlift.evaluations.common.moderators import dataset_covariates

    entries = entries or load_catalog()["datasets"]
    datasets, columns = [], []
    for entry in entries:
        dataset = load_dataset(entry, allow_download=False)
        name = entry.get("name", entry["id"])
        datasets.append({**dataset_covariates(dataset), "dataset_id": entry["id"], "dataset": name})
        for position, column in enumerate(dataset.metadata.text_columns):
            values = dataset.features[column].map(text_value)
            text = values[values.notna()].astype(str)
            kind = classify_text_column(dataset.features[column])
            columns.append({
                "dataset_id": entry["id"], "dataset": name, "task_type": dataset.metadata.task_type,
                "text_column": str(column), "position": position, "field_type": kind["field_type"],
                "cells": len(values), "nonempty": len(text),
                "median_text_chars": float(text.str.len().median()) if len(text) else np.nan,
                "missing_text_share": float(values.isna().mean()) if len(values) else np.nan,
                "repeated_text_share": float(text.duplicated(keep=False).mean()) if len(text) else np.nan,
            })
    return pd.DataFrame(datasets), pd.DataFrame(columns)


#: Field types from free text to codes; the legend and the stacked shares use this order.
FIELD_ORDER = ("long_text", "short_text", "categorical", "identifier_or_code", "numeric_text", "empty")


def _field_handles(present=None):
    from matplotlib.patches import Patch

    return [Patch(color=style.FIELD_TYPE_COLORS[k], label=style.FIELD_TYPE_LABELS[k])
            for k in FIELD_ORDER if present is None or k in present]


def _compact(value):
    if value >= 9500:
        return f"{value / 1000:.0f}k"
    return f"{value / 1000:.1f}k" if value >= 1000 else f"{value:.0f}"


def overview_figures(fields):
    """One page per dataset: size, columns, text-field mix, length, missing and repeated text.

    ``fields`` is the dataset table of `text_field_profile` (B6's moderator definitions).
    """
    from matplotlib.colors import to_rgb

    fields = fields[~fields.dataset_id.isin(_removed())]
    order = layout.ordered(fields).reset_index(drop=True)
    tasks = order.task_type.to_numpy()
    ink = [style.TASK_COLORS[t] for t in tasks]
    light = [tuple(0.55 + 0.45 * np.array(to_rgb(c))) for c in ink]
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 6, figsize=(style.PAPER_SPAN, 4.1), sharey=True,
                             gridspec_kw={"width_ratios": [1.0, 0.95, 1.2, 1.0, 0.8, 0.95]})
    # a Rows (log): a lollipop from the axis, so the log scale never implies a bar length.
    ax = axes[0]
    ax.hlines(y, 1e3, order.n_rows, color=light, linewidth=1.6)
    ax.scatter(order.n_rows, y, s=14, color=ink, zorder=3, linewidths=0)
    ax.set_xscale("log")
    ax.set_xlim(1e3, 1e6)
    ax.set_xticks([1e3, 1e4, 1e5], ["1k", "10k", "100k"])
    for i, value in enumerate(order.n_rows):
        ax.text(value * 1.35, i, _compact(value), va="center", fontsize=7, color=style.MEDIAN_COLOR)
    ax.set_title("a  Rows", fontsize=7.5)
    # b Text and non-text columns.
    ax = axes[1]
    ax.barh(y, order.n_text_fields, height=0.66, color=ink, linewidth=0)
    ax.barh(y, order.n_non_text_fields, left=order.n_text_fields, height=0.66,
            color=style.NON_TEXT_COLUMN_COLOR, linewidth=0)
    for i, row in order.iterrows():
        total = row.n_text_fields + row.n_non_text_fields
        ax.text(total + 0.8, i, f"{row.n_text_fields:.0f}+{row.n_non_text_fields:.0f}", va="center",
                fontsize=7, color=style.MEDIAN_COLOR)
    ax.set_xlim(0, 60)
    ax.set_xticks([0, 20, 40])
    ax.set_title("b  Columns", fontsize=7.5)
    # c Text-field types (share of the dataset's text columns).
    ax = axes[2]
    left = np.zeros(len(order))
    for kind in FIELD_ORDER:
        share = 100 * order[f"share_{kind}"].fillna(0).to_numpy()
        drawn = share > 0  # Zero-width segments would only add empty artists to the record.
        ax.barh(y[drawn], share[drawn], left=left[drawn], height=0.66, color=style.FIELD_TYPE_COLORS[kind], linewidth=0.5,
                edgecolor=style.BACKGROUND_COLOR)
        left += share
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_title("c  Types (%)", fontsize=7.5)
    # d Median nonempty text cell (characters, log).
    ax = axes[3]
    ax.hlines(y, 3, order.median_text_chars, color=light, linewidth=1.6)
    ax.scatter(order.median_text_chars, y, s=14, color=ink, zorder=3, linewidths=0)
    ax.set_xscale("log")
    ax.set_xlim(3, 1500)
    ax.set_xticks([10, 100], ["10", "100"])
    for i, value in enumerate(order.median_text_chars):
        ax.text(value * 1.3, i, f"{value:.0f}", va="center", fontsize=7, color=style.MEDIAN_COLOR)
    ax.set_title("d  Length", fontsize=7.5)
    # e, f Empty and repeated text cells (bars from zero, percent).
    for ax, column, title, limit in ((axes[4], "missing_text_share", "e  Empty", 40),
                                     (axes[5], "repeated_text_share", "f  Repeats", 100)):
        values = 100 * order[column].fillna(0)
        ax.barh(y, values, height=0.66, color=ink, linewidth=0)
        for i, value in enumerate(values):
            text = f"{value:.0f}" if value >= 0.5 else ("<1" if value > 0 else "0")
            ax.text(value + limit * 0.03, i, text, va="center", fontsize=7, color=style.MEDIAN_COLOR)
        ax.set_xlim(0, limit * 1.25)
        ax.set_xticks([0, limit // 2, limit], ["0", str(limit // 2), f"{limit}%"])
        ax.set_title(title, fontsize=7.5)
    for ax in axes:
        layout.light_grid(ax)
        layout.task_rules(ax, tasks)
        ax.tick_params(axis="x", labelsize=7)
    labels = [f"{name} · K={k:.0f}" if k == k else name for name, k in zip(order.dataset, order.n_classes)]
    layout.dataset_axis(axes[0], labels, tasks, fontsize=7.5, separators=False)
    present = {k for k in FIELD_ORDER if order[f"share_{k}"].fillna(0).gt(0).any()}
    # Column-major fill: tasks on the first legend row, field types on the second.
    from matplotlib.patches import Patch

    tasks_row = layout.task_handles()
    types_row = _field_handles(present)
    blank = Patch(color="none", label="")
    tasks_row += [blank] * (len(types_row) - len(tasks_row))
    handles = [h for pair in zip(tasks_row, types_row) for h in pair]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(types_row), fontsize=7,
               frameon=False, columnspacing=1.2)
    kept = order
    yield fig, "dataset_overview", (
        f"The {len(kept)} text datasets of the study "
        f"({(kept.task_type == 'binary_classification').sum()} binary, "
        f"{(kept.task_type == 'multiclass_classification').sum()} multiclass and "
        f"{(kept.task_type == 'regression').sum()} regression; K = number of classes). "
        "Label and bar colour give the task. (a) Rows, log scale. "
        "(b) Official text columns (coloured) and non-text columns (grey), labelled text+other. "
        "(c) Share of the dataset's text columns of each label-free field type, from fixed thresholds "
        "on nonempty values: numeric if at least 90% parse as numbers; categorical if at most 50 "
        "distinct values or under 5% distinct; identifier/code if at least 90% contain no whitespace "
        "and the median length is at most 16 characters; short text if the median length is below 60 "
        "characters; otherwise long text. (d) Median length in characters over all nonempty text "
        "cells, log scale. (e) Percentage of text cells that are empty (null, nonfinite or whitespace "
        "only). (f) Percentage of nonempty text cells whose exact value occurs more than once in the "
        "same column."
    )
