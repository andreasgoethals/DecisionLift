"""Shared labels, descriptive distributions and probability checks for Group A."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

from decisionlift.reporting import layout, style

TASKS = layout.TASK_LABELS


def short(name):
    return style.DECISION_SHORT.get(name, name)


def _models(names):
    """Use the registered display order when a panel has no empirical order."""
    names = set(names)
    return [n for n in style.DECISION_SHORT if n in names] + sorted(names - set(style.DECISION_SHORT))


def _ink(image, value):
    rgb = np.asarray(image.cmap(image.norm(value))[:3])
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    luminance = np.dot(linear, [.2126, .7152, .0722])
    return style.BACKGROUND_COLOR if luminance < .179 else style.TEXT_COLOR


def model_ticks(ax, names, *, axis="y", fontsize=8, rotation=45):
    """Use a single legible ink for names. The marks encode the measurement."""
    labels = [short(n) for n in names]
    if axis == "y":
        ax.set_yticks(range(len(names)), labels, fontsize=fontsize)
    else:
        ax.set_xticks(range(len(names)), labels, fontsize=fontsize, rotation=rotation,
                      ha="right" if rotation else "center", rotation_mode="anchor")
    ax.tick_params(axis=axis, length=0, labelcolor=style.MEDIAN_COLOR)


def row_guides(ax, count):
    """Alternating rows help readers follow the same model across panels."""
    for i in range(0, count, 2):
        ax.axhspan(i - 0.5, i + 0.5, color=style.ROW_BAND, linewidth=0, zorder=-2)
    ax.set_ylim(count - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    layout.light_grid(ax)


def distribution(ax, y, values):
    """Show observed spread, separate from sampling uncertainty. Leave missing rows blank."""
    color = style.A2_DIAGNOSTIC_COLORS[0]
    data = np.asarray(values, float)
    data = data[np.isfinite(data)]
    if not data.size:
        return
    lo, q1, median, q3, hi = np.quantile(data, [0, 0.25, 0.5, 0.75, 1])
    ax.hlines(y, lo, hi, color=style.NON_TEXT_COLOR, lw=0.9, zorder=2)
    if len(data) >= 4:
        ax.hlines(y, q1, q3, color=color, alpha=0.45, lw=4.2, zorder=3)
    ax.scatter(median, y, s=22, color=color, edgecolor=style.BACKGROUND_COLOR, linewidth=0.55, zorder=4)


def distribution_key(unit):
    return [
        Line2D([], [], color=style.NON_TEXT_COLOR, lw=1, label=f"Range across {unit}"),
        Line2D([], [], color=style.A2_DIAGNOSTIC_COLORS[0], lw=4, alpha=0.45, label="Middle 50%"),
        Line2D([], [], color=style.A2_DIAGNOSTIC_COLORS[0], ls="", marker="o", ms=4, label="Median"),
    ]


def dataset_rows(ax, names, tasks):
    """Directly label each task block, including in monochrome copies."""
    labels = list(names)
    tasks = list(tasks)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_ylim(len(labels) - .5, -.5)
    ax.tick_params(axis="y", length=0)
    # Dataset names align on the right, with a second column identifying the task.
    axis = ax.secondary_yaxis("left")
    axis.set_yticks(range(len(labels)), [layout.TASK_LABELS[t] for t in tasks], fontsize=7.5)
    axis.spines["left"].set_visible(False)
    axis.tick_params(length=0, pad=86)
    for i, tick in enumerate(axis.get_yticklabels()):
        if i and tasks[i] == tasks[i - 1]:
            tick.set_visible(False)
        tick.set_color(style.TASK_COLORS[tasks[i]])
        tick.set_fontweight("semibold")


def data_order(values, metric, *, descending=True, roster=None):
    """Models ordered by their median `metric` over datasets (ties and missing: roster order)."""
    roster = list(roster) if roster is not None else _models(values.provider)
    medians = values[values.metric.eq(metric)].groupby("provider").value.median() if "metric" in values \
        else values.groupby("provider").value.median()
    rank = {p: i for i, p in enumerate(roster)}
    sign = -1 if descending else 1
    return sorted(roster, key=lambda p: (np.isnan(medians.get(p, np.nan)),
                                         sign * medians.get(p, 0.0) if np.isfinite(medians.get(p, np.nan)) else 0,
                                         rank[p]))


def annotated_map(ax, values, *, cmap, norm, fmt, fontsize=None):
    """Heatmap with every finite cell annotated in contrasting ink; NaN cells stay blank."""
    values = np.asarray(values, float)
    image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=norm, aspect="auto",
                      interpolation="nearest")
    for i, j in zip(*np.isfinite(values).nonzero()):
        text = fmt(values[i, j])
        ax.text(j, i, text, ha="center", va="center", fontsize=fontsize or style.A_MAP_FONT,
                color=_ink(image, values[i, j]))
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    return image


def dataset_columns(ax, labels, tasks, *, fontsize=7, rules=True):
    """Dataset names on the x axis (rotated), with rules between task groups."""
    ax.set_xticks(range(len(labels)), labels, rotation=55, ha="right", rotation_mode="anchor", fontsize=fontsize)
    if rules:
        for k in range(1, len(tasks)):
            if tasks[k] != tasks[k - 1]:
                ax.axvline(k - 0.5, color="white", lw=2.0)
    ax.tick_params(axis="x", length=0)


def compact(value, digits=2):
    """'.62', '−.12', '1.4': drop the leading zero so annotations fit narrow cells."""
    text = f"{value:.{digits}f}"
    if text.startswith("0."):
        text = text[1:]
    elif text.startswith("-0."):
        text = "−" + text[2:]
    elif text.startswith("-"):
        text = "−" + text[1:]
    return "0" if text in (".00", "−.00", ".0", "−.0") else text


def probability_gap(left, right):
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or not a.size or not np.isfinite([a, b]).all():
        raise ValueError("Invalid paired Strands probability vectors")
    return float(np.max(np.abs(a - b)))


def paired_card_summary(runs, tolerance):
    """Compare the same archived requests across a complete two-card, two-seed diagnostic."""
    cards = {r["gpu_uuid"] for r in runs}
    seeds = {r["seed"] for r in runs}
    pairs = {(r["gpu_uuid"], r["seed"]) for r in runs}
    if len(runs) != 4 or len(cards) != 2 or len(seeds) != 2 or len(pairs) != 4:
        raise ValueError("Expected one Strands run per physical GPU and seed")
    reference = runs[0]
    same = ("job_id", "plan_sha256", "settings", "archive_settings", "source_hashes")
    for r in runs:
        if (r["schema"] != "jevpfn.strands_same_gpu_diagnostic.v1"
                or any(r[k] != reference[k] for k in same)
                or not r["hooks_preserve_readout"] or not r["requests"]
                or r["requests"].keys() != reference["requests"].keys()):
            raise ValueError("Strands runs use different requests or inference settings")
    stable = within = 0
    largest = 0.0
    for key, original in reference["requests"].items():
        cases = [r["requests"][key] for r in runs]
        if any(c["number"] != original["number"] or c["source"] != original["source"]
               or c["observed"]["model_inputs"] != original["observed"]["model_inputs"] for c in cases):
            raise ValueError("Strands runs have different archived answers or model inputs")
        gaps = [probability_gap(c["ordinary"], original["source"]) for c in cases]
        stable += all(probability_gap(c["ordinary"], original["ordinary"]) == 0 for c in cases)
        within += max(gaps) <= tolerance
        largest = max(largest, max(gaps))
    return {
        "requests": len(reference["requests"]),
        "fresh runs": len(runs),
        "identical on all four runs": stable,
        "within archive tolerance on all runs": within,
        "largest archive gap (pp)": round(100 * largest, 4),
        "same weight hashes on all runs": all(r["parameter_counts"] == reference["parameter_counts"] for r in runs),
    }
