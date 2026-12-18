"""Standard DecisionLift tables and figures, drawn from the summary tables ONLY (layer 3).

`report(suite)` loads `results/<suite>/summaries/` (never records or artifacts), saves every
figure whose data exist as a PDF through `FigureSaver` (styled by `reporting/style.py`) and
returns a printable text summary; `--site` adds the static results page (`reporting/site`).
A view whose data are not yet measured is named in the text and omitted from the figures,
never drawn as an empty panel. There is no composite score.

    leaderboard        primary utility with its dataset-bootstrap interval
    behaviour_profile  three behaviour axes per page, each on its applicable tasks
    cost               measured GPU-seconds per 1,000 requests with the recorded hardware
    predictor_matrix   mean paired gain per decision model and predictor (robustness view)
    utility_vs_cost    utility against cost, with the Pareto front
    behaviour_vs_utility  each measured behaviour axis against utility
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
def leaderboard_figure(board: pd.DataFrame, names: dict, status: str, *, level=.95):
    import matplotlib.pyplot as plt

    part = board[board.utility.notna()].sort_values("utility")
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 0.9 + 0.22 * len(part))))
    y = np.arange(len(part))
    err = np.vstack([part.utility - part.ci_low, part.ci_high - part.utility]).clip(min=0)
    colors = [style.decision_color(c) for c in part.component]
    has_interval = np.isfinite(err).all(axis=0)
    if has_interval.any():
        ax.errorbar(part.utility[has_interval], y[has_interval], xerr=err[:, has_interval],
                    fmt="none", ecolor=style.MEDIAN_COLOR, elinewidth=0.8, capsize=2)
    ax.scatter(part.utility, y, c=colors, s=22, zorder=3)
    ax.axvline(0, color=style.MISSING_COLOR, lw=0.8)
    ax.set_yticks(y, [_label(c, names) for c in part.component])
    ax.set_xlabel("Headroom-normalised gain over the same predictor without decision features")
    ax.grid(axis="x", color=style.GRID_COLOR, lw=0.5)
    caption = ("Paired gain is averaged first over the predictors selected for the headline score, then equally "
               f"over datasets. Bars show {level * 100:g}% percentile bootstrap intervals over datasets. "
               f"Aggregate status: {status}.")
    return fig, "leaderboard", caption


def _axis_label(label: str, better: str, panels: int) -> str:
    """Wrap metric names to fit the available panel width at print size."""
    width = max(13, min(30, 50 // panels))
    metric = fill(label, width=width, break_long_words=False, break_on_hyphens=False)
    return f"{metric}\n({better} is better)"


def behaviour_figure(behaviour: pd.DataFrame, names: dict, axes: list[str], *, observations=None, level=.95):
    import matplotlib.pyplot as plt

    partial = behaviour[behaviour.axis.isin(axes) & behaviour.status.eq("partial")]
    behaviour = behaviour[behaviour.axis.isin(axes) & behaviour.status.eq("measured")]
    fig, panels = plt.subplots(1, len(axes), sharey=True, squeeze=False,
                               figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.23 + 0.21 * behaviour.component.nunique())))
    order = sorted(behaviour.component.unique(), key=lambda c: _label(c, names).lower(), reverse=True)
    y = {c: i for i, c in enumerate(order)}
    for ax, axis in zip(panels[0], axes):
        part = behaviour[(behaviour.axis == axis) & (behaviour.status == "measured")]
        for i in range(0, len(order), 2):
            ax.axhspan(i - .5, i + .5, color=style.FAINT_COLOR, zorder=-2, lw=0)
        if observations is not None:
            raw = observations[observations.measure.eq(axis) & observations.component.isin(part.component)]
            raw = raw[np.isfinite(raw.value.astype(float))].sort_values(["component", "dataset"])
            offset = raw.groupby("component").cumcount().mod(3).sub(1).mul(.17)
            ax.scatter(raw.value, raw.component.map(y) + offset, s=6, c=style.MEDIAN_COLOR,
                       linewidths=0, alpha=.42, zorder=1)
        for row in partial[partial.axis.eq(axis) & partial.component.isin(order)].itertuples():
            ax.text(.5, y[row.component], f"{row.datasets}/{row.expected_datasets} datasets",
                    transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=6.5,
                    color=style.MEDIAN_COLOR)
        ys = part.component.map(y).to_numpy()
        err = np.vstack([part.value - part.ci_low, part.ci_high - part.value])
        has_interval = np.isfinite(err).all(axis=0)
        if has_interval.any():
            ax.hlines(ys[has_interval], part.ci_low[has_interval], part.ci_high[has_interval],
                      color=style.TEXT_COLOR, linewidth=.95, zorder=2)
        ax.scatter(part.value, ys, c=[style.decision_color(c) for c in part.component], s=20, zorder=3)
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
        column = behaviour[behaviour.axis.eq(axes[i])]
        label = column.label.iloc[0] if len(column) else axes[i]
        title = {"binary_auc": "Binary ROC AUC", "multiclass_auc": "Macro OvR AUC",
                 "regression_rho": "Regression ρ", "validity": "Meaning-following",
                 "stability": "Wording excess TV", "calibration": "Calibration error"}.get(axes[i], fill(label, 18))
        ax.set_title(f"{chr(97 + i)}  {title}", loc="left", fontsize=8)
    caption = ("Each coloured point is the mean over the complete set of eligible datasets for that model and measure. "
               f"Lines show {level:.0%} bootstrap intervals from resampling datasets. "
               + ("Small grey points show individual datasets, offset vertically to separate overlapping values. "
                  if observations is not None else "")
               + ("Counts show incomplete coverage. These cells have no mean. " if len(partial) else "")
               + "Panels from left to right report " + ", ".join(
                   str(behaviour.loc[behaviour.axis.eq(k), "label"].iloc[0]) for k in axes) + ".")
    return fig, "behaviour_profile", caption


def cost_figure(cost: pd.DataFrame, names: dict, metric: str):
    """Show cost in its original unit, with a meaningful zero even for free methods."""
    import matplotlib.pyplot as plt

    part = cost.loc[cost[metric].notna()].sort_values(metric)
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 0.9 + 0.2 * len(part))))
    values = part[metric].astype(float).to_numpy()
    y = np.arange(len(part))
    colors = [style.decision_color(c) for c in part.component]
    ax.hlines(y, 0, values, colors=colors, alpha=0.62, lw=1.6)
    ax.scatter(values, y, c=colors, s=22, zorder=3)
    span = float(np.max(values)) if values.size and values.max() > 0 else 1.0
    ax.set_xlim(-0.02 * span, 1.18 * span)
    for i, value in enumerate(values):
        ax.annotate(f"{value:.3g}", (value, i), xytext=(6, 0), textcoords="offset points",
                    color=style.MEDIAN_COLOR, va="center", fontsize=7)
    ax.set_yticks(y, [_label(c, names) for c in part.component], fontsize=7)
    hardware = ", ".join(sorted({str(h).upper() for h in part.hardware.dropna()})) or "unrecorded hardware"
    ax.set_xlabel(f"{cost_label(metric)} ({hardware})")
    ax.grid(axis="x", color=style.GRID_COLOR, lw=0.5)
    caption = (f"Measured extraction cost per model in {cost_label(metric)} on the recorded hardware. "
               "The lines start at zero. Shorter lines indicate lower cost.")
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
    bound = float(np.nanmax(np.abs(table.to_numpy()))) or 1.0
    image = ax.imshow(table.to_numpy(), cmap=style.EFFECT_CMAP, vmin=-bound, vmax=bound, aspect="auto")
    ax.set_yticks(range(len(table)), [_label(c, names) for c in table.index])
    ax.set_xticks(range(len(columns)), [style.PREDICTOR_LABELS.get(p, p) + ("*" if p in strong else "")
                                        for p in columns], rotation=30, ha="right")
    fig.colorbar(image, ax=ax, label="Mean paired gain")
    caption = ("Each cell shows the mean paired gain for a decision model and a predictor. An asterisk "
               "marks the predictors selected for the headline score.")
    return fig, "predictor_matrix", caption


def pareto(points: pd.DataFrame, x: str, y: str) -> pd.Series:
    """True for points not dominated by a cheaper-or-equal point with higher-or-equal utility."""
    keep = []
    for _, row in points.iterrows():
        dominated = ((points[x] <= row[x]) & (points[y] >= row[y]) & ((points[x] < row[x]) | (points[y] > row[y]))).any()
        keep.append(not dominated)
    return pd.Series(keep, index=points.index)


def utility_cost_figure(board: pd.DataFrame, names: dict, metric: str = "gpu_seconds_per_1000_requests"):
    import matplotlib.pyplot as plt

    part = board.dropna(subset=["utility", metric]).copy()
    part["front"] = pareto(part, metric, "utility")
    fig, ax = plt.subplots(figsize=style.figsize(style.WIDTH_FULL))
    ax.scatter(part[metric], part.utility, c=[style.decision_color(c) for c in part.component],
               s=24, zorder=3)
    front = part[part.front].sort_values(metric)
    ax.step(front[metric], front.utility, where="post", color=style.MEDIAN_COLOR, lw=0.8)
    for _, row in part.iterrows():
        ax.annotate(_label(row.component, names), (row[metric], row.utility), fontsize=6,
                    xytext=(3, 2), textcoords="offset points")
    log_scale = part[metric].gt(0).all() and not part.empty
    if log_scale:
        ax.set_xscale("log")
    ax.set_xlabel(cost_label(metric) + (" (log scale)" if log_scale else ""))
    ax.set_ylabel("Primary utility")
    ax.grid(color=style.GRID_COLOR, lw=0.5)
    return fig, "utility_vs_cost", "Primary utility against measured cost; the step line joins the Pareto front."


def behaviour_utility_figure(board: pd.DataFrame, behaviour: pd.DataFrame, names: dict, axes: list[str]):
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(1, len(axes), squeeze=False, sharey=True, figsize=style.figsize(style.WIDTH_FULL, 0.45))
    for i, (ax, axis) in enumerate(zip(panels[0], axes)):
        meta = behaviour[behaviour.axis == axis]
        part = board.dropna(subset=["utility", axis])
        ax.scatter(part[axis], part.utility, c=[style.decision_color(c) for c in part.component], s=18)
        ax.set_xlabel(_axis_label(meta.label.iloc[0], meta.better.iloc[0], len(axes)))
        ax.set_title(f"({chr(97 + i)})", loc="left")
        ax.grid(color=style.GRID_COLOR, lw=0.5)
    panels[0][0].set_ylabel("Primary utility")
    return fig, "behaviour_vs_utility", "Primary utility against each measured behaviour axis, one dot per decision model."


def figures(summaries: dict):
    """Generator of (figure, name, caption) for every view with data."""
    names = labels(summaries)
    have = measured(summaries)
    board, behaviour = summaries["leaderboard"], summaries["behaviour"]
    status = summaries["_sources"]["headline"]["status"]
    if have["utility"]:
        yield leaderboard_figure(board, names, status, level=summaries["_sources"].get("confidence_levels", {}).get("utility", .95))
    for start in range(0, len(have["axes"]), 3):
        fig, stem, caption = behaviour_figure(
            behaviour, names, have["axes"][start:start + 3], observations=summaries.get("site_per_dataset"),
            level=summaries["_sources"].get("confidence_levels", {}).get("behaviour", .95))
        yield fig, stem + (f"_{start // 3 + 1}" if start else ""), caption
    if have["cost"]:
        metric = cost_metric(summaries)
        yield cost_figure(summaries["cost"], names, metric)
    if have["matrix"]:
        yield matrix_figure(summaries["predictor_matrix"], names, summaries["_sources"]["headline"]["strong_predictors"])
    if have["utility"] and have["cost"] and (board.utility.notna() & board[metric].notna()).any():
        yield utility_cost_figure(board, names, metric)
    common_axes = [axis for axis in have["axes"] if have["utility"] and board[[axis, "utility"]].notna().all(axis=1).any()]
    for start in range(0, len(common_axes), 3):
        fig, stem, caption = behaviour_utility_figure(board, behaviour, names, common_axes[start:start + 3])
        yield fig, stem + (f"_{start // 3 + 1}" if start else ""), caption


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
        lines.append(f"Cost ({metric}): {len(part)} models, median {part[metric].median():.1f}, range "
                     f"{part[metric].min():.1f}-{part[metric].max():.1f} on "
                     f"{', '.join(sorted({str(h) for h in part.hardware.dropna()}))}.")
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
        text += f"\nFigure folder: {save.folder}"
    if site is not None:
        from decisionlift.reporting import site as site_page

        index = site_page.build(tables, Path(site), hub=getattr(suite, "hub", None))
        text += f"\nSite: {index}"
    return text
