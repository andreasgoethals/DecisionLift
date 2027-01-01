"""Standard DecisionLift tables and figures, drawn from the summary tables ONLY (layer 3).

`report(suite)` loads `results/<suite>/summaries/` (never records or artifacts), saves every
figure whose data exist as a PDF through `FigureSaver` (styled by `reporting/style.py`) and
returns a printable text summary; `--site` adds the static results page (`reporting/site`).
A view whose data are not yet measured is named in the text and omitted from the figures,
never drawn as an empty panel. There is no composite score.

    matched_additions  mean raw gains over three starting representations
    leaderboard        paired gain intervals and measured extraction costs
    extraction_frontier  efficient models on one measured GPU type
    behaviour_profile  direct discrimination, then robustness and calibration
    predictor_matrix   gain for each model and predictor
    within_task_links     behaviour and incremental gain within the same task
    behaviour_vs_utility  average profiles when within-task links are unavailable
"""

from __future__ import annotations

from pathlib import Path
from textwrap import fill

import numpy as np
import pandas as pd

from decisionlift.reporting import style

NOTEBOOK = "general/5_framework_results"
#: `figures/<FALLBACK_FOLDER>/` under the notebook output root when no study layout registers
#: `NOTEBOOK` (an installed wheel run outside a study checkout).
FALLBACK_FOLDER = "framework_results"


def labels(summaries: dict) -> dict:
    """Display names travel with the summary tables, including third-party models."""
    models = summaries["models"]
    column = "display_name" if "display_name" in models else "model"
    return dict(zip(models.component, models[column].fillna(models.component))) if column in models else {}


def _label(name, names):
    return style.DECISION_SHORT.get(name, names.get(name, name))


def cost_metric(summaries: dict) -> str | None:
    """Read the declared unit, including releases made before it was recorded in sources."""
    return summaries.get("_sources", {}).get("cost_metric", "gpu_seconds_per_1000_requests")


def cost_label(metric: str) -> str:
    return ("GPU-seconds per 1,000 requests" if metric == "gpu_seconds_per_1000_requests"
            else metric.replace("_", " "))


def measured(summaries: dict) -> dict:
    """Which views have data (the rest are reported as not yet measured)."""
    board, behaviour = summaries["leaderboard"], summaries["behaviour"]
    utility = "utility" in board and board.utility.notna().any()
    axes = [a for a in behaviour.axis.drop_duplicates() if ((behaviour.axis == a) & (behaviour.status == "measured")).any()]
    cost = summaries["cost"]
    metric = cost_metric(summaries)
    # A column of only missing values is read back with object dtype; coerce instead of failing.
    has_cost = metric in cost and np.isfinite(pd.to_numeric(cost[metric], errors="coerce").astype(float)).any()
    matrix = summaries["predictor_matrix"]
    has_matrix = not matrix.empty and np.isfinite(pd.to_numeric(matrix.gain, errors="coerce").astype(float)).any()
    return {"utility": bool(utility), "axes": axes, "cost": bool(has_cost), "matrix": bool(has_matrix)}


# -- figures ---------------------------------------------------------------------------------
def _hardware(panel: pd.DataFrame) -> pd.Series:
    devices = panel.get("hardware", pd.Series("", index=panel.index, dtype="string"))
    return devices.fillna("").astype(str).str.strip().str.upper()


def _one_device(panel: pd.DataFrame) -> str | None:
    systems = _hardware(panel).unique()
    if len(systems) != 1 or systems[0] in ("", "UNKNOWN", "UNRECORDED") or "," in systems[0]:
        return None
    return systems[0]


def leaderboard_figure(board: pd.DataFrame, names: dict, status: str, *, level=.95, metric=None,
                       after_tuning=None):
    """Align gain, incremental value beyond fine-tuning and extraction cost by model."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    part = board[board.utility.notna()].sort_values("utility")
    have_cost = metric in part and part[metric].notna().any()
    gpu = metric == "gpu_seconds_per_1000_requests"
    show_cost = have_cost and (not gpu or _one_device(part[part[metric].notna()]) is not None)
    additional = after_tuning is not None and not after_tuning.empty
    widths = [2.1] + ([1.22] if additional else []) + ([1.14] if show_cost else [])
    fig, grid = plt.subplots(1, len(widths), width_ratios=widths, sharey=True, squeeze=False,
                             figsize=(style.PAPER_SPAN, min(style.MAX_HEIGHT, .85 + .186 * len(part))))
    ax = grid[0, 0]
    y = np.arange(len(part))
    for panel in grid[0]:
        for i in y[::2]:
            panel.axhspan(i - .48, i + .48, color=style.FAINT_COLOR, zorder=-1, lw=0)
        panel.tick_params(axis="both", length=0, labelsize=7)
        panel.set_ylim(-.5, len(y) - .5)
    valid = part.ci_low.notna() & part.ci_high.notna()
    # Keep positive estimates on a common zero-based axis when only an uncertainty tail
    # crosses zero. A labelled arrow gives the full lower bound, including its sign.
    sensitivity = "lift_without_linear" in part and part.lift_without_linear.notna().any()
    offscreen = valid & part.ci_low.lt(0) & part.utility.ge(0).all()
    if sensitivity and part.lift_without_linear.lt(0).any():
        offscreen[:] = False
    lower = part.ci_low.mask(offscreen, 0)
    ax.hlines(y[valid], lower[valid], part.ci_high[valid], color=style.TOTAL_COLOR, lw=1.1)
    for i in np.flatnonzero(offscreen):
        ax.annotate(f"← {part.ci_low.iloc[i]:.1%}", (0, i), xytext=(0, 0), textcoords="offset points",
                    va="center", color=style.TEXT_COLOR, fontsize=7,
                    bbox={"facecolor": "white", "pad": .3, "edgecolor": "none"}, zorder=2)
    if sensitivity:
        ax.scatter(part.lift_without_linear, y + .24, marker="D", s=9, facecolors="none",
                   edgecolors=style.PAPER_INK, linewidths=.7, zorder=3)
    ax.scatter(part.utility, y, color=style.MODE_COLORS["both"], s=21, zorder=3)
    ax.axvline(0, color=style.P95_COLOR, ls=":", lw=.9)
    ax.set_yticks(y, [_label(c, names) for c in part.component])
    ax.set_title("Added to structured inputs", loc="left", fontsize=8.5)
    ax.set_xlabel("Share of gap closed")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left, right = ax.get_xlim()
    ax.set_xlim(left, right + .29 * (right - left))
    ax.locator_params(axis="x", nbins=4)
    for i, value in enumerate(part.utility):
        ax.text(.99, i, f"{value:.1%}", va="center", ha="right", fontsize=7, transform=ax.get_yaxis_transform())
    caption = (f"Dots show the share of the gap to a perfect score closed by adding a model's answers to the "
               "structured inputs. "
               f"Predictors are averaged within datasets and datasets receive equal weight. "
               f"Lines give {level:.0%} dataset bootstrap intervals.")
    if offscreen.any():
        caption += " An arrow labels a lower interval bound below zero."
    if sensitivity:
        caption += " Hollow diamonds omit the linear or logistic predictor on the same datasets."
    if additional:
        extra = grid[0, 1]
        extra.set_title("Added to fine-tuned E5", loc="left", fontsize=8.5)
        extra.set_xlim(0, 2)
        extra.spines[:].set_visible(False)
        extra.set_xticks([.5, 1.5], ["ΔAUC", "ΔR²"], fontsize=7.5)
        extra.axvline(1, color=style.GRID_COLOR, lw=.5)
        matched = after_tuning.set_index("component").reindex(part.component)
        for j, family in enumerate(("classification", "regression")):
            for i, value in enumerate(matched[family]):
                color = style.MEDIAN_COLOR
                label = "—"
                if np.isfinite(value):
                    color = style.WTL_COLORS["loss"] if value < 0 else style.PAPER_ACCENT
                    label = f"{value:+.4f}" if abs(value) >= .00005 else "≈0"
                extra.text(j + .5, i, label, ha="center", va="center", fontsize=7, color=color)
        caption += (" The middle columns give the raw gain over the same predictor with fine-tuned E5-small. "
                    "The two columns average AUC and R² changes separately over all tasks in each family, "
                    "including near-perfect baselines. Red values indicate a loss. A dash marks an "
                    "unavailable comparison.")
    if show_cost:
        cost_ax = grid[0, -1]
        values = pd.to_numeric(part[metric], errors="coerce")
        maximum = float(values.max()) or 1
        cost_ax.barh(y, values, height=.42, color=style.NON_TEXT_COLOR)
        cost_ax.set_xlim(0, maximum * 1.47)
        cost_ax.locator_params(axis="x", nbins=3)
        cost_ax.set_xlabel("GPU s / 1,000 requests" if metric == "gpu_seconds_per_1000_requests" else cost_label(metric))
        cost_ax.set_title("Extraction time" if metric.startswith("gpu") else "Extraction cost",
                          loc="left", fontsize=8.5)
        for i, value in enumerate(values):
            if pd.notna(value):
                cost_ax.text(value + maximum * .04, i, f"{value:.1f}", va="center", fontsize=7)
        hardware = _one_device(part[part[metric].notna()]) if gpu else None
        caption += " Bars show measured extraction cost" + (f" on {hardware}" if hardware else "") + ", excluding predictor training."
    elif have_cost:
        caption += " The hardware differs or is unrecorded, so GPU times are shown separately."
    if status != "confirmed":
        caption += f" Aggregate status is {status}."
    return fig, "leaderboard", caption


def _axis_label(label: str, better: str, panels: int) -> str:
    """Wrap metric names to fit the available panel width at print size."""
    width = max(13, min(30, 50 // panels))
    metric = fill(label, width=width, break_long_words=False, break_on_hyphens=False)
    return f"{metric}\n({better} is better)"


def behaviour_figure(behaviour: pd.DataFrame, names: dict, axes: list[str], *, level=.95):
    import matplotlib.pyplot as plt

    if not axes:
        raise ValueError("Select at least one behaviour measure")
    labels_by_axis = dict(zip(behaviour.axis, behaviour.label))
    partial = behaviour[behaviour.axis.isin(axes) & behaviour.status.eq("partial")]
    behaviour = behaviour[behaviour.axis.isin(axes) & behaviour.status.eq("measured")]
    order = sorted(set(behaviour.component) | set(partial.component), key=lambda c: _label(c, names).lower(),
                   reverse=True)
    fig, panels = plt.subplots(1, len(axes), sharey=True, squeeze=False,
                               figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.23 + 0.21 * len(order))))
    y = {c: i for i, c in enumerate(order)}
    for ax, axis in zip(panels[0], axes):
        part = behaviour[(behaviour.axis == axis) & (behaviour.status == "measured")]
        for i in range(0, len(order), 2):
            ax.axhspan(i - .5, i + .5, color=style.FAINT_COLOR, zorder=-2, lw=0)
        for row in partial[partial.axis.eq(axis) & partial.component.isin(order)].itertuples():
            ax.text(.5, y[row.component], f"{row.datasets}/{row.expected_datasets} datasets",
                    transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=7,
                    color=style.MEDIAN_COLOR)
        if part.empty:
            ax.set_xticks([])
            ax.set_ylim(-.5, max(1, len(order)) - .5)
            if not partial.axis.eq(axis).any():
                ax.text(.5, .5, "No observations", transform=ax.transAxes,
                        ha="center", va="center", fontsize=7, color=style.MEDIAN_COLOR)
            continue
        ys = part.component.map(y).to_numpy()
        err = np.vstack([part.value - part.ci_low, part.ci_high - part.value])
        has_interval = np.isfinite(err).all(axis=0)
        if has_interval.any():
            ax.hlines(ys[has_interval], part.ci_low[has_interval], part.ci_high[has_interval],
                      color=style.TEXT_COLOR, linewidth=.95, zorder=2)
        color = style.BEHAVIOUR_COLORS["A1" if axis in _PROPERTIES_A1 else "A2"]
        ax.scatter(part.value, ys, color=color, s=20, zorder=3)
        better = part.better.iloc[0] if len(part) else "higher"
        n = part.expected_datasets.iloc[0] if len(part) and "expected_datasets" in part else None
        unit = f"{int(n)} datasets · " if pd.notna(n) else ""
        ax.set_xlabel(f"{unit}{better} is better", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.locator_params(axis="x", nbins=4)
        ax.set_ylim(-.5, len(order)-.5)
        ax.grid(axis="x", color=style.GRID_COLOR, lw=0.5)
    panels[0][0].set_yticks(list(y.values()), [_label(c, names) for c in order])
    for i, ax in enumerate(panels[0]):
        label = str(labels_by_axis.get(axes[i], axes[i]))
        title = {"binary_auc": "Binary AUC", "multiclass_auc": "Multiclass AUC",
                 "regression_rho": "Regression ρ", "validity": "Meaning reversal",
                 "stability": "Rewording", "field_order": "Field order", "option_order": "Option order",
                 "calibration": "Calibration error"}.get(axes[i], fill(label, 18))
        phase = "A1" if axes[i] in _PROPERTIES_A1 else "A2" if axes[i] in _PROPERTIES_A2 else chr(97 + i)
        ax.set_title(f"{phase}   {title}", loc="left", fontsize=8)
    for shared, reference in [({"binary_auc", "multiclass_auc"}, .5),
                              ({"stability", "field_order", "option_order"}, 0.)]:
        panels_in_group = [ax for ax, axis in zip(panels[0], axes)
                           if axis in shared and behaviour.axis.eq(axis).any()]
        if not panels_in_group:
            continue
        lo = min(reference, *(ax.get_xlim()[0] for ax in panels_in_group))
        hi = max(reference, *(ax.get_xlim()[1] for ax in panels_in_group))
        for ax in panels_in_group:
            ax.set_xlim(lo, hi)
            ax.axvline(reference, color=style.P95_COLOR, ls=":", lw=.9)
    if set(axes) <= {"stability", "field_order", "option_order"}:
        fig.suptitle("How much do probabilities move beyond an unchanged replay?", fontsize=9.5)
    elif set(axes) <= {"binary_auc", "multiclass_auc", "regression_rho"}:
        fig.suptitle("How much outcome information do the answers capture?", fontsize=9.5)
    elif set(axes) == {"calibration", "validity"}:
        fig.suptitle("Does confidence match accuracy? Do answers follow a change in meaning?", fontsize=9.5)
    caption = ""
    if not behaviour.empty:
        caption += "Points show means over all eligible datasets for each model and measure. "
        if behaviour[["ci_low", "ci_high"]].notna().all(axis=1).any():
            caption += f"Lines show {level:.0%} bootstrap intervals from resampling datasets. "
    if len(partial):
        caption += "Counts show incomplete coverage. These cells have no mean. "
    caption += "Panels from left to right report " + ", ".join(str(labels_by_axis.get(k, k)) for k in axes) + "."
    return fig, "behaviour_profile", caption


def cost_figure(cost: pd.DataFrame, names: dict, metric: str):
    """Show cost in its original unit, with a meaningful zero even for free methods."""
    import matplotlib.pyplot as plt

    part = cost.loc[cost[metric].notna()].copy()
    gpu = metric == "gpu_seconds_per_1000_requests"
    device = _one_device(part) if gpu else None
    grouped = gpu and not device
    if grouped:
        part["_device"] = _hardware(part).replace({"": "unrecorded", "UNKNOWN": "unrecorded", "UNRECORDED": "unrecorded"})
        part = part.sort_values(["_device", metric])
    else:
        part = part.sort_values(metric)
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 0.9 + 0.2 * len(part))))
    values = part[metric].astype(float).to_numpy()
    y = np.arange(len(part))
    colors = style.MODE_COLORS["per_column"]
    ax.hlines(y, 0, values, colors=colors, alpha=0.62, lw=1.6)
    ax.scatter(values, y, color=colors, s=22, zorder=3)
    span = float(np.max(values)) if values.size and values.max() > 0 else 1.0
    ax.set_xlim(-0.02 * span, 1.18 * span)
    for i, value in enumerate(values):
        ax.annotate(f"{value:.3g}", (value, i), xytext=(6, 0), textcoords="offset points",
                    color=style.MEDIAN_COLOR, va="center", fontsize=7)
    ticks = [_label(c, names) for c in part.component]
    if grouped:
        ticks = [f"{label} · {system}" for label, system in zip(ticks, part["_device"])]
    ax.set_yticks(y, ticks, fontsize=7)
    ax.set_xlabel(cost_label(metric) + (f" ({device})" if device else ""))
    ax.grid(axis="x", color=style.GRID_COLOR, lw=0.5)
    caption = (f"Measured extraction cost per model in {cost_label(metric)} on the recorded hardware. "
               "The lines start at zero. Shorter lines indicate lower cost.")
    if grouped:
        caption = ("Allocated GPU time per 1,000 requests. Compare times only within one known hardware type. "
                   "Mixed and unrecorded devices are shown for reference.")
    return fig, "cost", caption

def matrix_figure(matrix: pd.DataFrame, names: dict, strong: list[str]):
    import matplotlib.pyplot as plt

    table = matrix.pivot_table(index="component", columns="predictor", values="gain")
    table = table.loc[table.mean(axis=1).sort_values(ascending=False).index]
    columns = [p for p in strong if p in table.columns] + [p for p in table.columns if p not in strong]
    table = table[columns]
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.2 + 0.22 * len(table))))
    if table.empty:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No finite paired gains", ha="center", va="center", transform=ax.transAxes)
        return fig, "predictor_matrix", "The available controls yield no measurable paired gain."
    values = table.to_numpy(dtype=float)
    bound = float(np.nanmax(np.abs(values))) or 1.0
    image = ax.imshow(values, cmap=style.EFFECT_CMAP, vmin=-bound, vmax=bound, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        if not np.isfinite(value):
            continue
        r, g, b = image.cmap(image.norm(value))[:3]
        ink = style.BACKGROUND_COLOR if .299*r + .587*g + .114*b < .50 else style.TEXT_COLOR
        ax.text(j, i, f"{value:.1%}", ha="center", va="center", fontsize=7.5, color=ink)
    ax.set_yticks(range(len(table)), [_label(c, names) for c in table.index])
    labels = []
    for p in columns:
        n = matrix[matrix.predictor.eq(p)].get("datasets")
        count = f"\n{int(n.min())} tasks" if n is not None and n.nunique() == 1 else ""
        labels.append(style.PREDICTOR_LABELS.get(p, p) + count)
    ax.set_xticks(range(len(columns)), labels)
    ax.tick_params(length=0, labelsize=7.5)
    ax.xaxis.tick_top()
    ax.set_title("How much of the remaining gap does each predictor close?", pad=10, loc="left")
    caption = ("Each cell averages the gain from adding decision features to the indicated predictor over "
               "its own eligible datasets. Green denotes a gain and brown a loss. Each column can include "
               "a different set of tasks, so a row average need not equal the leaderboard score.")
    return fig, "predictor_matrix", caption


_PREDICTION_COLUMNS = {"dataset", "predictor", "metric", "evaluation", "status", "arm", "component", "variant", "value"}


def verified_reference(sources: dict, models: pd.DataFrame) -> dict:
    """Use a fixed study roster only if each measured component has its pinned revision."""
    refs = (sources.get("answer_reporting") or {}).get("reference", {})
    if not refs or not {"kind", "component", "revision"} <= set(models):
        return {}
    panel = models.loc[models.kind.eq("decision") & models.component.isin(refs)]
    if len(panel) != len(refs) or panel.component.duplicated().any() or panel.revision.isna().any():
        return {}
    return refs if panel.set_index("component").revision.to_dict() == refs else {}


def _matched_panels(scores: pd.DataFrame, sources: dict, models: pd.DataFrame):
    """Describe the benefit of adding both sets of answers to three fixed baselines.

    Use the original reference roster so adding a contributor cannot change the
    comparison. Release only complete predictor-by-dataset panels. Preserve raw
    task units and the exact matched arms in the public download.
    """
    refs = verified_reference(sources, models)
    predictors = sources["headline"].get("strong_predictors", [])
    tasks = [d["id"] for d in sources["datasets"]]
    if not refs or not predictors or not tasks or scores.empty:
        return
    design = [
        ("B1", "non_text", None, None, "non_text_plus_both", None),
        ("B2", "non_text_plus_frozen_e5", "e5_small_v2", "per_column/32",
         "non_text_plus_both_plus_frozen_e5", "encoder-e5_small_v2+per_column/32"),
        ("B3", "non_text_plus_tar", "e5_small_v2_tar", "per_column/32",
         "non_text_plus_tar_plus_both", "encoder-e5_small_v2_tar+per_column/32"),
    ]
    keys = ["dataset", "predictor"]
    expected = pd.MultiIndex.from_product([tasks, predictors], names=keys)
    for phase, base_arm, component, variant, combined_arm, combined_view in design:
        phase_scores = scores[scores.evaluation.eq(phase)]
        base = phase_scores[phase_scores.arm.eq(base_arm)]
        if component is None:
            base = base[base.component.eq(base.predictor) & base.variant.isna()]
        else:
            base = base[base.component.eq(component) & base.variant.eq(variant)]
        plus = phase_scores[phase_scores.arm.eq(combined_arm) & phase_scores.component.isin(refs)]
        plus = plus[plus.variant.eq(combined_view) if combined_view else plus.variant.isna()]
        if base.duplicated(keys).any() or plus.duplicated(keys + ["component"]).any() or plus.empty:
            continue
        baseline = base.set_index(keys).reindex(expected)
        values = plus.pivot(index=keys, columns="component", values="value").reindex(index=expected, columns=list(refs))
        metrics = plus.pivot(index=keys, columns="component", values="metric").reindex(index=expected, columns=list(refs))
        if (not np.isfinite(values.to_numpy(dtype=float)).all()
                or not np.isfinite(baseline.value.to_numpy(dtype=float)).all()
                or not metrics.eq(baseline.metric, axis=0).all(axis=None)):
            continue
        yield phase, baseline, values, combined_arm


def _complete_panels(summaries: dict) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Validate all baseline and model cells against the reference roster and task metrics."""
    scores = summaries.get("per_dataset")
    if scores is None or scores.empty or not _PREDICTION_COLUMNS.issubset(scores):
        return {}
    ok = scores[scores.status.eq("ok") & scores.metric.isin(("roc_auc", "roc_auc_ovr_macro", "r2"))]
    panels = list(_matched_panels(ok, summaries["_sources"], summaries["models"]))
    if len(panels) != 3:
        return {}
    first = panels[0][1].metric
    if first.groupby(level="dataset").nunique().ne(1).any() or any(
            not first.equals(base.metric) for _, base, _, _ in panels[1:]):
        return {}
    return {phase: (base, values) for phase, base, values, _ in panels}


def matched_scores(summaries: dict) -> dict[str, pd.DataFrame]:
    """Scores with answers added to no text (B1), frozen E5 (B2) and tuned E5 (B3).

    Each table has one row per dataset and predictor and one column per reference model. The
    result is empty unless all three comparisons are complete.
    """
    return {phase: scores for phase, (_, scores) in _complete_panels(summaries).items()}


def gain_order_checks(summaries: dict, *, margin: float = 0.) -> pd.DataFrame:
    """Check both decreases on each fixed model, then on the median-model summary.

    A row holds one dataset and predictor. Each difference uses the baseline for its own
    starting inputs. `margin` is a descriptive check in that dataset's score units.
    """
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("Choose a finite, non-negative margin")
    panels = _complete_panels(summaries)
    if not panels:
        return pd.DataFrame()
    structured, frozen, tuned = (
        values.sub(base.value, axis=0) for base, values in (panels[k] for k in ("B1", "B2", "B3"))
    )
    falls = (structured > frozen + margin) & (frozen > tuned + margin)
    middle = frozen.median(axis=1)
    return pd.DataFrame({
        "unit": panels["B1"][0].metric.map(lambda metric: "R²" if metric == "r2" else "AUC"),
        "models": len(falls.columns),
        "both_decreases": falls.sum(axis=1),
        "both_and_positive": (falls & (tuned > margin)).sum(axis=1),
        "median_decreases": (structured.median(axis=1) > middle + margin)
                            & (middle > tuned.median(axis=1) + margin),
    }).reset_index()


def fixed_model_comparisons(summaries: dict, *, omit_predictor: str | None = None,
                            margin: float = 0., by_predictor: bool = False) -> pd.DataFrame:
    """Compare replacement and addition for the very same model within each predictor and task.

    The counts describe repeated cells. A reversal requires both differences to exceed
    the margin in opposite directions. The conditional median uses only those cells.
    Separately check whether combining the inputs beats each input used alone.
    """
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("Choose a finite, non-negative margin")
    panels = _complete_panels(summaries)
    if not panels:
        return pd.DataFrame()
    answers = panels["B1"][1]
    predictors = answers.index.get_level_values("predictor")
    if omit_predictor is not None and omit_predictor not in predictors:
        raise ValueError(f"Unknown predictor {omit_predictor!r}")
    rows = []
    for phase in ("B2", "B3"):
        base, together = panels[phase]
        for unit, mask in (("AUC", base.metric.ne("r2")), ("R²", base.metric.eq("r2"))):
            eligible = mask if omit_predictor is None else mask & (predictors != omit_predictor)
            for predictor in predictors.unique() if by_predictor else [None]:
                selected = eligible if predictor is None else eligible & (predictors == predictor)
                if not selected.any():
                    continue
                reference = base.loc[selected, "value"].astype(float)
                worse = answers.loc[selected].lt(reference - margin, axis=0).to_numpy(dtype=bool)
                added = together.loc[selected].sub(reference, axis=0).to_numpy(dtype=float)
                improved = together.loc[selected].gt(reference + margin, axis=0).to_numpy(dtype=bool)
                reversal = worse & improved
                beats_answers = together.loc[selected].gt(answers.loc[selected] + margin).to_numpy(dtype=bool)
                rows.append(dict(evaluation=phase, unit=unit, comparisons=worse.size,
                                 beats_both_references=int((improved & beats_answers).sum()),
                                 worse_alone=int(worse.sum()), improves_together=int(improved.sum()),
                                 worse_alone_but_helps=int(reversal.sum()),
                                 median_gain_in_these=float(np.median(added[reversal])) if reversal.any() else np.nan))
                if by_predictor:
                    rows[-1]["predictor"] = predictor
    return pd.DataFrame(rows)


def complement_cells(scores: pd.DataFrame, sources: dict, models: pd.DataFrame) -> list[dict]:
    """Give each reference decision model one vote within a matched predictor and dataset."""
    rows = []
    for _, baseline, values, combined_arm in _matched_panels(scores, sources, models):
        panel = baseline[["evaluation", "metric", "arm", "value"]].rename(columns={"value": "baseline"})
        panel["augmented_arm"] = combined_arm
        panel["models"] = len(values.columns)
        panel["median_score"] = values.median(axis=1)
        panel["change"] = panel.median_score - panel.baseline
        panel["mean_score"] = values.mean(axis=1)
        panel["mean_change"] = panel.mean_score - panel.baseline
        rows.extend(panel.reset_index().to_dict("records"))
    return rows


_DIAGNOSTICS = {
    "binary_auc": "Binary AUC", "multiclass_auc": "Multiclass AUC",
    "regression_rho": "Outcome ordering", "calibration": "Calibration error",
    "validity": "Meaning followed", "stability": "Wording change",
    "field_order": "Field order change", "option_order": "Option order change",
}
_PROPERTIES_A1 = ("binary_auc", "multiclass_auc", "regression_rho", "calibration")
_PROPERTIES_A2 = ("validity", "stability", "field_order", "option_order")


def gain_after_tuning(summaries: dict) -> pd.DataFrame:
    """Keep AUC and R² separate on the fixed complete B3 roster of the release."""
    scores = summaries.get("per_dataset")
    if scores is None or not _PREDICTION_COLUMNS.issubset(scores):
        return pd.DataFrame()
    ok = scores[scores.status.eq("ok") & scores.evaluation.eq("B3")
                & scores.metric.isin(("roc_auc", "roc_auc_ovr_macro", "r2"))]
    if ok.empty:
        return pd.DataFrame()
    for _, baseline, values, _ in _matched_panels(ok, summaries["_sources"], summaries["models"]):
        gains = values.sub(baseline.value, axis=0)
        grouped = gains.groupby(baseline.metric.eq("r2")).mean()
        if len(grouped) == 2 and baseline.groupby(level="dataset").metric.nunique().eq(1).all():
            return grouped.rename(index={False: "classification", True: "regression"}).T.reset_index()
    return pd.DataFrame()


def within_task_links(summaries: dict) -> pd.DataFrame:
    """Descriptive Spearman correlations across the fixed models within each task.

    Correlate each raw Group A diagnostic with the extra score over the same
    predictor and representation. Preserve the sign of errors and instability.
    Keep a common set of complete models across the three contrasts, including
    for near-perfect baselines where a small denominator can magnify a change.
    """
    axes = summaries.get("site_per_dataset")
    columns = ["dataset", "predictor", "axis", "models", "B1", "B2", "B3"]
    empty = pd.DataFrame(columns=columns)
    if axes is None or axes.empty or not {"dataset", "component", "measure", "value"} <= set(axes):
        return empty
    panels = matched_scores(summaries)
    if not panels:
        return empty
    reference = panels["B1"]
    # Subtracting a single matched baseline preserves the ordering of models.
    ranks = {phase: values.rank(axis=1) for phase, values in panels.items()}
    subset = axes[axes.component.isin(reference.columns) & axes.measure.isin(_DIAGNOSTICS)]
    if subset.duplicated(["dataset", "component", "measure"]).any() or subset.empty:
        return empty
    diagnostics = subset.pivot(index=["dataset", "measure"], columns="component", values="value")
    diagnostics = diagnostics.reindex(columns=reference.columns).astype(float)
    diagnostics = diagnostics[np.isfinite(diagnostics).all(axis=1)]
    if diagnostics.empty or len(reference.columns) < 3:
        return empty
    x = diagnostics.rank(axis=1)
    records = []
    for predictor in reference.index.unique("predictor"):
        frame = pd.DataFrame(index=x.index)
        for phase, table in ranks.items():
            y = table.xs(predictor, level="predictor").reindex(x.index.get_level_values("dataset"))
            y.index = x.index
            # A constant rank vector has no defined correlation.
            with np.errstate(divide="ignore", invalid="ignore"):
                frame[phase] = x.corrwith(y, axis=1)
        records.append(frame.dropna().assign(predictor=predictor, models=len(reference.columns)))
    return pd.concat(records).reset_index().rename(columns={"measure": "axis"})[columns]


def within_task_figure(links: pd.DataFrame, changes: pd.DataFrame | None = None):
    import matplotlib.pyplot as plt

    cols = list(_BASELINES)
    by_task = links.groupby(["axis", "dataset"], as_index=False)[cols].mean()
    axes = [k for k in _DIAGNOSTICS if k in set(by_task.axis)]
    panels = {}
    if changes is not None and not changes.empty:
        for family in style.TASK_FAMILIES:
            tasks = changes.loc[changes.family == family, "dataset"]
            selected = by_task[by_task.dataset.isin(tasks)]
            if not selected.empty:
                panels[family.title()] = selected
    if not panels:
        panels = {"All tasks": by_task}
    n = len(panels)
    fig, grid = plt.subplots(1, n, figsize=(style.PAPER_SPAN if n > 1 else style.PAPER_COLUMN,
                                          .57 + .225 * len(axes)), squeeze=False, layout="none")
    fig.subplots_adjust(left=.245 if n > 1 else .50, bottom=.025, top=1 - .52 / fig.get_figheight(),
                        right=.997, wspace=.08)
    for j, (name, data) in enumerate(panels.items()):
        ax = grid[0, j]
        groups = data.groupby("axis")
        means = groups[cols].mean().reindex(axes).to_numpy()
        counts = groups.size().reindex(axes, fill_value=0)
        ax.set_facecolor(style.FAINT_COLOR)
        image = ax.imshow(means, cmap=style.EFFECT_CMAP, vmin=-1, vmax=1, aspect="auto")
        ax.grid(False)
        ax.spines[:].set_visible(False)
        ax.set_yticks(range(len(axes)), [_DIAGNOSTICS[k] for k in axes] if j == 0 else [])
        ax.set_xlim(-.52, 3.28)
        ax.set_xticks([0, 1, 2, 2.91], ["Table", "+ Frozen", "+ Tuned", "n"])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=3, labelsize=7)
        ax.set_title(name, pad=4, color=style.PAPER_INK, weight="bold", fontsize=8)
        for i, count in enumerate(counts):
            ax.text(2.91, i, str(count) if count else "–", color=style.PREDICTOR_INK,
                    ha="center", va="center", fontsize=7)
            for k, value in enumerate(means[i]):
                if not np.isfinite(value):
                    ax.text(k, i, "–", ha="center", va="center", color=style.PAPER_RULE, fontsize=7)
                    continue
                r, g, b = image.cmap(image.norm(value))[:3]
                ink = style.BACKGROUND_COLOR if .299*r + .587*g + .114*b < .50 else style.TEXT_COLOR
                ax.text(k, i, f"{value:+.2f}", ha="center", va="center", color=ink, fontsize=7)
    return fig, "within_task_links", (
        "Spearman correlation across decision models between each diagnostic and the gain in AUC or R² "
        "over structured inputs, the same inputs with frozen E5 or with fine-tuned E5. "
        "We average within-task correlations over predictors, then over datasets. The count n includes "
        "only datasets with complete diagnostics and defined correlations. Dashes mark missing or "
        "inapplicable cells. Green denotes a positive correlation. Error and sensitivity retain their "
        "original signs.")


_BASELINES = {"B1": "Structured", "B2": "+ Frozen E5", "B3": "+ Tuned E5"}


def matched_changes(summaries: dict) -> pd.DataFrame:
    """One row per dataset and starting point, with both reductions over the same roster."""
    scores = summaries.get("per_dataset")
    if scores is None or not _PREDICTION_COLUMNS.issubset(scores):
        return pd.DataFrame()
    ok = scores[scores.status.eq("ok") & scores.metric.isin(("roc_auc", "roc_auc_ovr_macro", "r2"))]
    cells = pd.DataFrame(complement_cells(ok, summaries["_sources"], summaries["models"]))
    if cells.empty or set(cells.evaluation) != set(_BASELINES):
        return pd.DataFrame()
    if not cells.groupby("dataset").metric.nunique().eq(1).all():
        return pd.DataFrame()
    # Scale within predictor first. A perfect baseline leaves no finite gap and must
    # not cause that predictor to disappear silently from a dataset mean.
    gaps = 1 - cells.baseline
    cells["gap_fraction"] = cells.change / gaps.where(gaps.gt(0))
    quantities = ["baseline", "median_score", "change", "mean_score", "mean_change", "gap_fraction"]
    groups = cells.groupby(["evaluation", "dataset", "metric"])
    means = groups[quantities].mean()
    means.loc[groups.gap_fraction.count().ne(groups.size()), "gap_fraction"] = np.nan
    by_dataset = means.reset_index()
    return by_dataset.assign(family=np.where(by_dataset.metric.eq("r2"), "regression", "classification"))


def gain_overview(changes: pd.DataFrame) -> pd.DataFrame:
    """Use raw units within each task family. Datasets have equal weight."""
    if changes.empty:
        return pd.DataFrame()
    return changes.groupby(["family", "evaluation"], as_index=False).agg(
        datasets=("dataset", "nunique"), before=("baseline", "mean"),
        after=("median_score", "mean"), delta=("change", "mean"),
        delta_using_mean=("mean_change", "mean"))


def gain_overview_figure(changes: pd.DataFrame):
    """Three matched additions, with dataset dispersion at single-column width."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    families = [f for f in style.TASK_FAMILIES if f in set(changes.family)]
    fig = plt.figure(figsize=(style.PAPER_COLUMN, 1.24 * len(families)), layout="none")
    for pos, family in enumerate(families):
        block = changes[changes.family == family]
        unit = "AUC" if family == "classification" else "R²"
        y = 1 - (pos + 1) / len(families)
        ax = fig.add_axes([.337, y + .217 / len(families), .462, .545 / len(families)])
        fig.text(.017, y + .86 / len(families), f"{family.title()}   ·   Δ{unit}",
                 fontsize=8, weight="bold", color=style.PAPER_INK)
        fig.text(.99, y + .86 / len(families), "Mean", ha="right", fontsize=7, color=style.PAPER_INK)
        ax.grid(False)
        ax.spines[:].set_visible(False)
        ax.axvline(0, lw=.8, color=style.PAPER_RULE)
        for i, (phase, label) in enumerate(_BASELINES.items()):
            # A deterministic vertical offset separates overlapping dataset marks.
            vals = block[block.evaluation == phase].sort_values("dataset").change.to_numpy()
            offsets = .061 * (np.arange(len(vals)) % 7 - 3) if len(vals) > 1 else np.zeros(1)
            ax.scatter(vals, i + offsets, color=style.PAPER_DOT, alpha=.72, lw=0, s=12, zorder=2)
            ax.scatter(vals.mean(), i, color=style.PAPER_ACCENT, marker="D", s=28,
                       edgecolor=style.BACKGROUND_COLOR, lw=.65, zorder=3)
            for x, word, align in [(-.695, f"{phase}  {label}", "left"), (1.42, f"{vals.mean():+.4f}", "right")]:
                ax.text(x, i, word, fontsize=7, va="center", ha=align, color=style.PAPER_INK,
                        transform=ax.get_yaxis_transform())
        ax.set_ylim(len(_BASELINES) - .52, -.48)
        ax.set_yticks([])
        ax.margins(x=.08)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
        ax.tick_params(axis="x", length=2, pad=2, labelsize=7)
    return fig, "matched_additions", (
        "Change after adding joint and per-field decision probabilities to the same tabular predictor. "
        "B1 uses structured inputs and text availability. B2 and B3 also include frozen or fine-tuned "
        "E5-small, respectively. Dots show datasets. We take the median change across the fixed model "
        "roster for each predictor, then average predictors. Diamonds and labels give the mean across "
        "datasets. Zero marks no change. AUC and R² use separate scales.")


def matched_text_gains(summaries: dict) -> pd.DataFrame:
    """Compare the same question-derived features on top of frozen and adapted E5."""
    scores = summaries.get("per_dataset")
    if scores is None or not _PREDICTION_COLUMNS.issubset(scores):
        return pd.DataFrame()
    ok = scores[scores.status.eq("ok") & scores.evaluation.isin(("B2", "B3"))
                & scores.metric.isin(("roc_auc", "roc_auc_ovr_macro", "r2"))]
    cells = pd.DataFrame(complement_cells(ok, summaries["_sources"], summaries["models"]))
    if cells.empty or set(cells.evaluation) != {"B2", "B3"}:
        return pd.DataFrame()
    pairs = cells.pivot(index=["dataset", "metric", "predictor"], columns="evaluation", values="change")
    if pairs.isna().any(axis=None):
        return pd.DataFrame()
    return pairs.groupby(level=["dataset", "metric"])[["B2", "B3"]].mean().reset_index()


def _dataset_names(sources):
    """Use the study's short names only for the matching catalogue revision."""
    from decisionlift.core.registry import discover

    plugins = discover("datasets")
    names = {}
    for row in sources.get("datasets", []):
        key = row["id"]
        plugin = plugins.get(key)
        name = row.get("name") or key
        if plugin and plugin.meta.revision == row.get("revision"):
            name = (getattr(plugin, "catalog_entry", None) or {}).get("name") or name
        names[key] = name
    return names


def text_gain_figure(gains: pd.DataFrame, *, labels: dict | None = None):
    """Show the residual signal above each embedding without pooling outcome scales."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    groups = [(title, part.sort_values("B3")) for title, part in (
        ("Classification  ·  change in AUC", gains[gains.metric.ne("r2")]),
        ("Regression  ·  change in R²", gains[gains.metric.eq("r2")]),
    ) if not part.empty]
    fig, axes = plt.subplots(len(groups), 1, squeeze=False, layout="none", figsize=(style.WIDTH_FULL, min(
        style.MAX_HEIGHT, .8 + .44 * len(groups) + .17 * len(gains))))
    for ax, (title, part) in zip(axes[:, 0], groups):
        positions = np.arange(len(part))
        names = [fill((labels or {}).get(name, name), width=26) for name in part.dataset]
        ax.grid(axis="y", visible=False)
        ax.axvline(0, color=style.MEDIAN_COLOR, lw=.8)
        ax.plot([part.B2, part.B3], [positions - .12, positions + .12], color=style.MISSING_COLOR, lw=1.2)
        for column, marker, colour, label in [
            ("B2", "o", style.DECISION_EMBEDDING_COLOR, "Added to generic E5"),
            ("B3", "D", style.DECISION_TAR_COLOR, "Added to fine-tuned E5"),
        ]:
            ax.scatter(part[column], positions + (-.12 if column == "B2" else .12), marker=marker, s=19, facecolors=colour,
                       edgecolors=style.BACKGROUND_COLOR, linewidth=.45, zorder=3, label=label)
        ax.set_yticks(positions, names)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.tick_params(length=0, pad=3)
        ax.set_title(title, loc="left")
        ax.margins(x=.06, y=.09)
    fig.subplots_adjust(left=.30, right=.97, top=.86, bottom=.07, hspace=.45)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncols=2, frameon=False)
    return fig, "answers_beyond_embeddings", (
        "How much do decision probabilities add when the predictor already has text? "
        "Each point compares the same predictor with and without the answers. We take the median "
        "change across the fixed model roster, then the mean across predictors for each dataset. "
        "Both versions use E5-small with 32 components per field. Points left of zero indicate harm. "
        "The two task families have separate scales.")


def pareto(points: pd.DataFrame, x: str, y: str) -> pd.Series:
    """True for points not dominated by a cheaper-or-equal point with higher-or-equal utility."""
    keep = []
    for _, row in points.iterrows():
        dominated = ((points[x] <= row[x]) & (points[y] >= row[y]) & ((points[x] < row[x]) | (points[y] > row[y]))).any()
        keep.append(not dominated)
    return pd.Series(keep, index=points.index)


def efficiency_figure(board: pd.DataFrame, names: dict, metric: str):
    """Only compare measured, like-for-like GPU time and complete B1 scores."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    if metric != "gpu_seconds_per_1000_requests" or not {metric, "hardware", "utility"} <= set(board):
        return None
    part = board.dropna(subset=[metric, "utility"]).copy()
    part[metric] = pd.to_numeric(part[metric], errors="coerce")
    part = part.loc[np.isfinite(part[metric]) & part[metric].gt(0) & np.isfinite(part.utility)]
    device = _one_device(part)
    if len(part) < 2 or not device:
        return None
    best = part[pareto(part, metric, "utility")].sort_values([metric, "component"])
    # The frontier is a sequence of observed points. The steps show the best
    # observed score at that budget, without interpolating between models.
    fig, (ax, table) = plt.subplots(1, 2, layout="none", width_ratios=(1.34, 1),
                                    figsize=(style.PAPER_SPAN, max(2.16, .66 + .206 * len(best))))
    fig.subplots_adjust(left=.085, bottom=.435 / fig.get_figheight(), top=.94, right=.985, wspace=.105)
    ink, colour = style.PAPER_INK, style.PAPER_ACCENT
    ax.step(best[metric], best.utility, where="post", color=colour, lw=1.15, zorder=1)
    ax.scatter(part[metric], part.utility, lw=.5, edgecolors=style.BACKGROUND_COLOR, color=style.PAPER_DOT, s=22)
    ax.scatter(best[metric], best.utility, lw=.65, edgecolors=style.BACKGROUND_COLOR, color=colour,
               marker="D", s=32, zorder=3)
    ax.set_ylabel("B1 gap closed", fontsize=8)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel(f"Allocated {device} seconds per 1,000 requests", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.margins(x=.065, y=.09)
    table.set_axis_off()
    for x, name, align in [(0, "Efficient models", "left"), (.75, "Seconds", "right"), (1, "B1", "right")]:
        table.text(x, 1, name, ha=align, va="top", fontsize=7.5, color=ink, weight="bold", transform=table.transAxes)
    for i, (_, row) in enumerate(best.iterrows()):
        y = 1 - (i + 1.28) / (len(best) + .8)
        table.scatter(.016, y, marker="D", s=13, lw=0, color=colour, transform=table.transAxes)
        for x, value, align in [(.062, fill(_label(row.component, names), width=20, max_lines=1,
                                           placeholder="…"), "left"),
                                (.75, f"{row[metric]:.1f}", "right"), (1, f"{row.utility:.1%}", "right")]:
            table.text(x, y, value, ha=align, va="center", color=ink, fontsize=7.5, transform=table.transAxes)
    return fig, "extraction_frontier", (
        f"Share of the gap to a perfect score closed over structured inputs (B1) versus allocated {device} "
        "time per 1,000 distinct requests. A row can generate several requests. A diamond marks a model "
        "for which no other model is both at least as accurate and at least as fast with a strict advantage "
        "in one measure. Steps connect point estimates in order of time. Timings exclude predictor training.")


def matched_associations(summaries: dict) -> pd.DataFrame:
    """Spearman across models on tasks shared by one behavioural measure and lift.

    Each model must have both measurements on every shared task. Keep raw measure
    direction so that less-is-better measures do not silently change sign.
    """
    cells = summaries["site_per_dataset"]
    result = []
    for axis in measured(summaries)["axes"]:
        valid = summaries["behaviour"]
        complete = set(valid.loc[valid.axis.eq(axis) & valid.status.eq("measured"), "component"])
        joint = cells[cells.measure.isin([axis, "utility"])].pivot(
            index=["component", "dataset"], columns="measure", values="value")
        if not {"utility", axis} <= set(joint):
            continue
        paired = joint[[axis, "utility"]].dropna().reset_index()
        paired = paired[paired.component.isin(complete)]
        tasks = paired.dataset.nunique()
        if not tasks:
            continue
        grouped = paired.groupby("component")
        scores = grouped[[axis, "utility"]].mean().loc[grouped.size().eq(tasks)]
        if len(scores) >= 3 and scores.nunique().min() > 1:
            rho = scores.rank().corr().loc[axis, "utility"]
            result.append((axis, tasks, len(scores), rho))
    return pd.DataFrame(result, columns=["axis", "datasets", "models", "rho"])


def association_figure(associations):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=style.figsize(style.WIDTH_FULL, .53))
    names = _DIAGNOSTICS
    rows = associations.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(rows))
    ax.set_yticks(y, [names.get(k, k) for k in rows.axis])
    ax.set_xlim(-1.06, 1.6)
    ax.set_xticks([-1, -.5, 0, .5, 1])
    ax.axvline(0, color=style.MEDIAN_COLOR, lw=.9)
    for i, r in enumerate(rows.itertuples()):
        color = style.MODE_COLORS["per_column"] if r.rho >= 0 else style.MODE_COLORS["joint"]
        ax.hlines(i, 0, r.rho, color=color, lw=1.6)
        ax.scatter(r.rho, i, color=color, s=22, zorder=4)
        ax.text(1.31, i, f"{r.rho:+.2f}", ha="right", va="center", fontsize=8)
        ax.text(1.59, i, f"{r.datasets}/{r.models}", va="center", ha="right", fontsize=7)
    for x, text in [(1.31, "ρ"), (1.59, "D/M")]:
        ax.text(x, len(y)-.25, text, fontsize=7, weight="bold", ha="right")
    ax.set_ylim(-.55, len(y)+.2)
    ax.set_title("Which behaviours go with larger prediction gains?", loc="left")
    ax.tick_params(length=0, labelsize=8)
    ax.set_xlabel("Spearman correlation across model averages on matching datasets")
    ax.grid(axis="x", color=style.GRID_COLOR, lw=.55)
    return fig, "behaviour_vs_utility", (
        "Each row compares a raw measure with lift on the same tasks. D/M gives the numbers of datasets "
        "and complete models. Positive values indicate more lift at larger raw values, including larger "
        "errors or changes. These descriptive associations do not measure effects within a task."
    )


def behaviour_utility_figure(board: pd.DataFrame, behaviour: pd.DataFrame, names: dict, axes: list[str]):
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(1, len(axes), squeeze=False, sharey=True, figsize=style.figsize(style.WIDTH_FULL, 0.45))
    for i, (ax, axis) in enumerate(zip(panels[0], axes)):
        meta = behaviour[behaviour.axis == axis]
        part = board.dropna(subset=["utility", axis])
        ax.scatter(part[axis], part.utility, color=style.MODE_COLORS["both"], s=18)
        ax.set_xlabel(_axis_label(meta.label.iloc[0], meta.better.iloc[0], len(axes)))
        ax.set_title(f"({chr(97 + i)})", loc="left")
        ax.grid(color=style.GRID_COLOR, lw=0.5)
    panels[0][0].set_ylabel("Primary utility")
    return fig, "behaviour_vs_utility", "Primary utility against each measured behaviour axis, one dot per decision model."


def leaderboard_view(summaries: dict) -> pd.DataFrame:
    """Retain the published ranking and add sensitivities on its exact eligible tasks.

    Historical snapshots include a ratio of pooled raw AUC and R² changes. Keep
    it in the source files for reproduction, away from current comparisons.
    """
    board = summaries["leaderboard"].drop(columns="tar_gain_share", errors="ignore").copy()
    pairs = summaries.get("paired_gains")
    predictors = summaries.get("_sources", {}).get("headline", {}).get("strong_predictors", [])
    if (not predictors or pairs is None or pairs.empty or not {"component", "utility", "datasets"} <= set(board)
            or not {"component", "predictor", "dataset", "gain"} <= set(pairs)):
        return board
    measured = board[board.utility.notna()]
    include = pairs.component.isin(measured.component) & pairs.predictor.isin(predictors)
    if not include.any():
        return board
    gains = pairs[include].pivot(index=["component", "dataset"], columns="predictor", values="gain")
    panel = gains.reindex(columns=predictors).dropna()
    rows = panel.mean(axis=1)
    group = rows.groupby(level="component")
    mean = group.mean()
    # Do not silently include additional datasets when dropping a predictor.
    ok = measured.component.map(group.size()).eq(measured.datasets) & np.isclose(
        measured.component.map(mean), measured.utility, rtol=0, atol=1e-12)
    complete = measured.loc[ok, "component"]
    board["median_dataset_lift"] = board.component.map(group.median().reindex(complete))
    if "linear" in predictors and len(predictors) > 1:
        reduced = panel.drop(columns="linear").mean(axis=1).groupby(level="component").mean()
        board["lift_without_linear"] = board.component.map(reduced.reindex(complete))
    return board


def _large_loss_note(summaries: dict, names: dict, *, matrix=False) -> str:
    """Identify a loss larger than the entire remaining gap without changing the mean."""
    pairs = summaries.get("paired_gains")
    if pairs is None or pairs.empty:
        return ""
    headline = summaries["_sources"]["headline"]
    if matrix:
        shown = summaries["predictor_matrix"].dropna(subset=["gain"])
        pairs = pairs.merge(shown[["component", "predictor"]].drop_duplicates(), on=["component", "predictor"])
    else:
        board = summaries["leaderboard"]
        if "utility" in board:
            board = board.dropna(subset=["utility"])
        pairs = pairs[pairs.component.isin(board.component)]
    losses = pairs[np.isfinite(pairs.score)
                   & pairs.predictor.isin(headline.get("strong_predictors", []))
                   & np.isfinite(pairs.gain) & pairs.gain.lt(-1)]
    if losses.empty:
        return ""
    worst = losses.nsmallest(1, "gain").iloc[0]
    task = _dataset_names(summaries["_sources"]).get(worst.dataset, worst.dataset)
    predictor = style.PREDICTOR_LABELS.get(worst.predictor, worst.predictor)
    return (f" The largest loss is retained. On {task}, adding {_label(worst.component, names)} "
            f"to {predictor} changes the score from {worst.baseline:.3f} to {worst.score:.3f}.")


def figures(summaries: dict, section=None):
    """Yield the full report or one named section for an explanatory notebook."""
    if section not in (None, "leaderboard", "gain", "association", "behaviour"):
        raise ValueError(f"Unknown results section {section!r}")
    names = labels(summaries)
    have = measured(summaries)
    board, behaviour = summaries["leaderboard"], summaries["behaviour"]
    status = summaries["_sources"]["headline"]["status"]
    levels = summaries["_sources"].get("confidence_levels", {})
    metric = cost_metric(summaries)
    inline_cost = have["utility"] and have["cost"] and metric in board and board[metric].notna().any()
    if section in (None, "leaderboard", "gain") and have["utility"]:
        changes = matched_changes(summaries) if section != "leaderboard" else pd.DataFrame()
        if not changes.empty:
            yield gain_overview_figure(changes)
        fig, name, caption = leaderboard_figure(
            leaderboard_view(summaries), names, status, level=levels.get("utility", .95),
            metric=metric if inline_cost else None, after_tuning=gain_after_tuning(summaries),
        )
        yield fig, name, caption + _large_loss_note(summaries, names)
        if inline_cost and section != "leaderboard":
            frontier = efficiency_figure(board, names, metric)
            if frontier is not None:
                yield frontier
    if section in (None, "gain") and have["matrix"]:
        fig, name, caption = matrix_figure(
            summaries["predictor_matrix"], names, summaries["_sources"]["headline"]["strong_predictors"]
        )
        yield fig, name, caption + _large_loss_note(summaries, names, matrix=True)
    if section in (None, "gain"):
        gains = matched_text_gains(summaries)
        if not gains.empty:
            yield text_gain_figure(gains, labels=_dataset_names(summaries["_sources"]))
    if section in (None, "association") and have["utility"] and have["axes"] and "site_per_dataset" in summaries:
        associations = matched_associations(summaries)
        links = within_task_links(summaries)
        if not links.empty:
            yield within_task_figure(links, matched_changes(summaries))
        elif not associations.empty:
            # Partial releases can support averages before full within-task panels exist.
            yield association_figure(associations)
    if section in (None, "gain") and have["cost"] and not inline_cost:
        yield cost_figure(summaries["cost"], names, metric)
    if section not in (None, "behaviour"):
        return
    groups = [_PROPERTIES_A1[:3], ("calibration", "validity"), _PROPERTIES_A2[1:]]
    extra = [a for a in have["axes"] if a not in _PROPERTIES_A1 + _PROPERTIES_A2]
    groups.extend(extra[start:start + 3] for start in range(0, len(extra), 3))
    count = 0
    for group in groups:
        axes = [a for a in group if a in have["axes"]]
        if axes:
            count += 1
            fig, stem, caption = behaviour_figure(behaviour, names, axes, level=levels.get("behaviour", .95))
            yield fig, stem + (f"_{count}" if count > 1 else ""), caption


def display_section(summaries, section, save):
    """Render a notebook section at print size and close figures after embedding."""
    import matplotlib.pyplot as plt

    from decisionlift.reporting.notebook_display import display_local

    style.apply()
    for fig, name, caption in figures(summaries, section):
        try:
            save(fig, name, caption=caption)
            display_local(fig)
        finally:
            plt.close(fig)


# -- text ------------------------------------------------------------------------------------
def text_summary(summaries: dict) -> str:
    sources, have = summaries["_sources"], measured(summaries)
    names = labels(summaries)
    head = sources["headline"]
    lines = [f"DecisionLift results: suite {sources['suite']} (version {sources['suite_version']}), "
             f"{sources['records']} score records."]
    if head["status"] == "not_configured":
        lines.append("This suite does not define a headline ranking.")
    else:
        lines.append(f"Headline aggregate {head['status']} with predictors {', '.join(head['strong_predictors'])} "
                     f"({head['strong_predictor_rule']}).")
    board = summaries["leaderboard"]
    if have["utility"]:
        level = summaries["_sources"].get("confidence_levels", {}).get("utility", .95)
        lines.append(f"Primary utility ({level * 100:g}% dataset-bootstrap interval):")
        for row in board[board.utility.notna()].itertuples():
            lines.append(f"  {_label(row.component, names):<22} {row.utility:+.4f} [{row.ci_low:+.4f}, {row.ci_high:+.4f}] "
                         f"over {int(row.datasets)} datasets")
    elif head["status"] != "not_configured":
        lines.append("Primary utility is awaiting eligible out-of-fold predictions.")
    behaviour = summaries["behaviour"]
    for axis in summaries["behaviour"].axis.drop_duplicates():
        part = behaviour[(behaviour.axis == axis) & (behaviour.status == "measured")]
        if part.empty:
            source = behaviour[behaviour.axis == axis].source.iloc[0] if (behaviour.axis == axis).any() else "-"
            lines.append(f"Behaviour {axis}: not yet measured ({source}).")
            continue
        best = part.sort_values("value", ascending=part.better.iloc[0] == "lower").iloc[0]
        lines.append(f"Behaviour {axis} ({part.label.iloc[0]}, {part.better.iloc[0]} is better): {len(part)} models, "
                     f"best {_label(best.component, names)} {best.value:.4f}, median {part.value.median():.4f}.")
    cost = summaries["cost"]
    if have["cost"]:
        metric = cost_metric(summaries)
        part = cost[cost[metric].notna()]
        if metric == "gpu_seconds_per_1000_requests" and not _one_device(part):
            lines.append(f"Cost ({metric}): {len(part)} models. GPU times are hardware-specific.")
            for row, device in zip(part.itertuples(), _hardware(part)):
                lines.append(f"  {_label(row.component, names)} ({device or 'unrecorded'}) {getattr(row, metric):.1f}")
        else:
            device = _one_device(part)
            suffix = f" on {device}" if device else ""
            lines.append(f"Cost ({metric}): {len(part)} models, median {part[metric].median():.1f}, range "
                         f"{part[metric].min():.1f}-{part[metric].max():.1f}{suffix}.")
    else:
        lines.append("Cost: not yet measured.")
    lines.append(f"Robustness: predictor matrix {'available' if have['matrix'] else 'not yet measured'}; "
                 f"mean Kendall tau {head['mean_kendall_tau'] if head['mean_kendall_tau'] is not None else 'n/a'}.")
    models = summaries["models"]
    gate = [c for c in models.columns if c.startswith("gate_")]
    if gate:
        counts = models[gate[0]].value_counts().to_dict()
        lines.append(f"Gate {gate[0][5:]}: {counts}.")
    return "\n".join(lines)


def _saver(out: Path | None):
    """The figure saver: `out` if given, else the framework notebook's folder, else a fallback."""
    from decisionlift.core.utils import paths
    from decisionlift.reporting import figures as figure_saving

    if out is not None:
        return figure_saving.DirectorySaver(Path(out))
    if paths.layout().notebook(NOTEBOOK) is not None:
        return figure_saving.FigureSaver(NOTEBOOK)
    return figure_saving.DirectorySaver(paths.figures_dir() / FALLBACK_FOLDER)


def report(suite, root: Path | None = None, *, site: Path | None = None, save=None, display: bool = False,
           out: Path | None = None) -> str:
    """Save the standard figures (PDF) and return the text summary.

    `save` is a figure saver. By default figures go to `out` when given, else to the framework
    results notebook's `FigureSaver` folder in a study checkout, else (an installed wheel with no
    study layout) to `figures/framework_results/` under the notebook output root. `site`
    additionally writes the static results page there, linked to the suite's `hub`.
    """
    import matplotlib.pyplot as plt

    from decisionlift.results import summaries as summary_tables

    tables = summary_tables.load(suite.name, root)
    style.apply()
    save = save if save is not None else _saver(out)
    drawn = []
    for fig, name, caption in figures(tables):
        save(fig, name, caption=caption)
        if display:
            from decisionlift.reporting.notebook_display import display_local

            display_local(fig)
        plt.close(fig)
        drawn.append(name)
    text = text_summary(tables)
    text += f"\nFigures: {', '.join(drawn) if drawn else 'none (no measured view)'}."
    if drawn and getattr(save, "folder", None) is not None:
        folder = Path(save.folder)
        if folder.is_relative_to(Path.cwd()):
            folder = folder.relative_to(Path.cwd())
        text += f"\nFigure folder: {folder}"
    if site is not None:
        from decisionlift.reporting import site as site_page

        index = site_page.build(tables, Path(site), hub=getattr(suite, "hub", None))
        text += f"\nSite: {index}"
    return text
