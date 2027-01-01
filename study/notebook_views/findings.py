"""The figures that carry the study's argument, in the order the notebooks use them.

One reading convention holds throughout. A dataset is one observation. Arms with answers use the
median score over the complete roster of decision models within each dataset and predictor, and
the four predictors are then averaged. AUC and R² never share an axis. Green marks the answers,
blue frozen E5, purple fine-tuned E5, orange the supervised probe and grey the absence of text.

Every generator yields ``(figure, name, caption)`` and nothing for an empty table.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import offset_copy

from decisionlift.reporting import layout, style
from study import label_budgets, paired_effects
from study.notebook_views.group_b import ordered_datasets, shade_rows

UNIT = {"classification": "AUC", "regression": "R²"}
INK, MUTED, RULE = style.PREDICTOR_INK, style.TOTAL_COLOR, style.NON_TEXT_COLOR
MODELS_NOTE = ("Arms with answers use the median score over the 16 decision models within each dataset "
               "and predictor.")
METRIC_NOTE = "Classification uses binary or macro one-vs-rest ROC AUC and regression uses R²."


def _families(table):
    return [f for f in style.TASK_FAMILIES if f in set(table.task_family)]


def _signed(value, digits=3):
    if abs(value) < .5 * 10 ** -digits:
        return "≈0"
    return f"{value:+.{digits}f}".replace("-", "−")


def _names(ax, order, names, *, show=True):
    ax.set_yticks(range(len(order)), [names[d] for d in order])
    ax.set_ylim(len(order) - .5, -.5)
    ax.tick_params(axis="y", length=0, labelleft=show, labelsize=7.5)
    ax.tick_params(axis="x", labelsize=7)
    ax.spines["left"].set_visible(False)


def _zero(ax, axis="x"):
    (ax.axvline if axis == "x" else ax.axhline)(0, color=INK, lw=.8, zorder=1)


def _dot(**kw):
    return Line2D([], [], ls="", marker=kw.pop("marker", "o"), ms=kw.pop("ms", 5), mec="white", mew=.4, **kw)


# ------------------------------------------------------------------ the central comparison

#: Tables named on the central figure, with label offsets in points.
_SCATTER_LABELS = {
    "classification": {"BIN_TEXT_JIGSAW_TOXICITY": (6, 0, "left"), "BIN_TEXT_FAKE_JOB_POSTING": (5, 6, "left"),
                       "BIN_TEXT_KICKSTARTER_FUNDING": (-6, 3, "right")},
    "regression": {"REG_TEXT_VIDEO_GAMES_SALES": (-7, 1, "right"), "REG_TEXT_ROTTEN_TOMATOES": (24, -21, "right"),
                   "REG_TEXT_MERCARI_MARKETPLACE": (-6, 4, "right"), "REG_TEXT_BABIES_PRICES": (-4, 9, "center")},
}
EMBEDDINGS = {"frozen": ("Frozen E5", style.FROZEN_COLOR, "o"), "tuned": ("Fine-tuned E5", style.TUNED_COLOR, "D")}


def replace_versus_add(effects):
    """Each dataset twice: what happens if answers replace the embedding, and if they join it."""
    if effects.empty:
        return
    _, _, names = ordered_datasets(effects.dataset_id)
    families = _families(effects)
    fig, axes = plt.subplots(1, len(families), squeeze=False, figsize=(style.PAPER_SPAN, 3.1))
    for ax, family in zip(axes[0], families):
        part = effects[effects.task_family.eq(family)]
        wide = part.pivot(index="dataset_id", columns="embedding", values=["replace", "add"])
        span = max(np.abs(part["replace"]).max() * 1.14, 1e-4)
        top = max(np.abs(part["add"]).max() * 1.14, 1e-4)
        ax.axvspan(-span, 0, color=style.FAINT_COLOR, lw=0, zorder=-3)
        ax.plot(wide["replace"].T, wide["add"].T, color=style.GRID_COLOR, lw=1, zorder=1)
        for key, (_, color, marker) in EMBEDDINGS.items():
            ax.scatter(wide["replace"][key], wide["add"][key], s=30, marker=marker, color=color,
                       edgecolors="white", linewidths=.5, zorder=3)
        for dataset, (dx, dy, align) in _SCATTER_LABELS[family].items():
            if dataset in wide.index:
                row = wide.loc[dataset]
                ax.annotate(names[dataset].removesuffix(" Marketplace"), (row["replace", "frozen"], row["add", "frozen"]), xytext=(dx, dy),
                            textcoords="offset points", ha=align, va="center", fontsize=7, color=INK)
        ax.axvline(0, color=INK, lw=.8, zorder=2)
        ax.axhline(0, color=INK, lw=.8, zorder=2)
        ax.set_xlim(-span, span)
        ax.set_ylim(min(-.09 * top, part["add"].min() * 1.14), top)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(labelsize=7)
        layout.light_grid(ax, axis="y")
        ax.set_title(f"{family.title()} · {part.dataset_id.nunique()} datasets", fontsize=8.5)
        ax.set_xlabel(f"Answers replace the embedding (change in {UNIT[family]})")
        ax.set_ylabel(f"Answers join the embedding (change in {UNIT[family]})")
    handles = [_dot(marker=m, color=c, label=label) for label, c, m in EMBEDDINGS.values()]
    handles.append(Patch(color=style.FAINT_COLOR, label="Replacement lowers the score"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=7.5)
    yield fig, "replace_versus_add", (
        "Each dataset appears once per E5-small embedding and a line joins its two points. The horizontal axis "
        "gives the score with answers minus the score with the embedding. The vertical axis gives the score "
        "with both minus the score with the embedding, so both axes subtract the same score. All inputs include "
        f"the structured columns and text availability flags. {MODELS_NOTE} Differences are averaged over the four tabular predictors. "
        f"{METRIC_NOTE}")


def _effect_grid(panels, *, order_by, name, caption, height):
    """Dataset rows by comparison columns. Each panel owns its scale and prints the dataset mean."""
    first = panels[order_by]["effects"]
    ids, _, names = ordered_datasets(first.dataset_id)
    families = _families(first)
    orders = {f: first[first.task_family.eq(f)].sort_values("value", ascending=False).dataset_id.tolist()
              for f in families}
    fig, axes = plt.subplots(len(families), len(panels), figsize=(style.PAPER_SPAN, height), squeeze=False,
                             sharey="row", height_ratios=[len(orders[f]) for f in families])
    for i, family in enumerate(families):
        order = orders[family]
        # Panels in one row share the unit, so they share the scale too.
        blocks = [p["effects"] for p in panels] + [e for p in panels for e in p.get("others", {}).values()]
        values = np.concatenate([b[b.task_family.eq(family)][["value", "low", "high"]].to_numpy(float).ravel()
                                 for b in blocks])
        low, high = min(0, values.min()), max(0, values.max())
        pad = .05 * (high - low)
        for j, panel in enumerate(panels):
            ax = axes[i, j]
            shade_rows(ax, len(order), start=0)
            _zero(ax)
            part = panel["effects"].set_index("dataset_id").loc[order]
            y = np.arange(len(order))
            ink = np.where(part.value.gt(0), style.ANSWER_COLOR, panel["color"])
            ax.hlines(y, part.low, part.high, colors=ink, lw=1.2, alpha=.55, zorder=2)
            for (_, marker), other in panel.get("others", {}).items():
                rows = other.set_index("dataset_id").loc[order]
                ax.scatter(rows.value, y, marker=marker, s=15, facecolors="white", edgecolors=MUTED,
                           linewidths=.8, zorder=3)
            ax.scatter(part.value, y, s=24, c=ink, edgecolors="white", linewidths=.5, zorder=4)
            ax.set_xlim(low - pad, high + pad)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            layout.light_grid(ax)
            _names(ax, order, names, show=j == 0)
            ax.set_xlabel(f"Change in {UNIT[family]}\nmean {_signed(part.value.mean())} · "
                          f"higher on {int(part.value.gt(0).sum())} of {len(part)}", fontsize=7.5)
            if i == 0:
                ax.set_title(panel["title"], fontsize=8.5)
        axes[i, 0].set_ylabel(family.title(), fontsize=8.5, fontweight="bold", labelpad=6)
    return fig, axes, name, caption


def frozen_embedding(gains):
    """Replace frozen embeddings, or keep them and add the answers."""
    replace = paired_effects.by_dataset(paired_effects.effect(gains, paired_effects.ANSWERS, paired_effects.FROZEN))
    add = paired_effects.by_dataset(
        paired_effects.effect(gains, paired_effects.FROZEN_ANSWERS, paired_effects.FROZEN))
    if replace.empty or add.empty:
        return
    others = {}
    for key, arm in zip((("E5-large", "s"), ("Qwen3-0.6B", "^")), paired_effects.OTHER_ENCODERS):
        table = paired_effects.effect(gains, paired_effects.ANSWERS, arm)
        if not table.empty:
            others[key] = paired_effects.by_dataset(table)
    fig, axes, name, caption = _effect_grid(
        [dict(title="Replace the frozen embedding", effects=replace, others=others, color=style.FROZEN_COLOR),
         dict(title="Add answers to frozen E5-small", effects=add, color=style.FROZEN_COLOR)],
        order_by=1, height=4.6, name="b2_replace_or_add", caption=(
            "Left, score with answers minus score with a frozen embedding. Filled dots use E5-small and hollow "
            "markers use the two larger encoders. Right, score with E5-small and answers minus score with "
            "E5-small. Dots average the four tabular predictors and lines span them (E5-small only). Green "
            "marks a higher mean with answers and blue a lower one. Embeddings keep 32 principal components "
            f"per text field. {MODELS_NOTE} {METRIC_NOTE} Panels in a row share the horizontal scale."))
    handles = [_dot(color=style.ANSWER_COLOR, label="Higher with answers"),
               _dot(color=style.FROZEN_COLOR, label="Lower with answers")]
    handles += [Line2D([], [], ls="", marker=m, ms=4, mfc="white", mec=MUTED, mew=.8, label=f"Against {label}")
                for label, m in others]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=7.5)
    yield fig, name, caption


def label_trained_text(gains):
    """The same questions once the text representation has learned from the training labels."""
    P = paired_effects
    specs = [("Replace the probe", P.ANSWERS, P.PROBE, style.PROBE_COLOR),
             ("Replace fine-tuned E5", P.ANSWERS, P.TUNED, style.TUNED_COLOR),
             ("Add to fine-tuned E5", P.TUNED_ANSWERS, P.TUNED, style.TUNED_COLOR)]
    panels = [dict(title=title, effects=P.by_dataset(P.effect(gains, new, old)), color=color)
              for title, new, old, color in specs]
    if any(p["effects"].empty for p in panels):
        return
    fig, axes, name, caption = _effect_grid(panels, order_by=2, height=4.6, name="b3_replace_or_add", caption=(
        "Paired differences in held-out score. The probe is a cross-fitted classifier on frozen E5-small that "
        "returns as many columns per field as the answers. Fine-tuned E5-small learns from the training labels "
        "and keeps 32 principal components per field. Dots average the four tabular predictors and lines span "
        "them. Green marks a higher mean with answers. Orange and purple mark a lower mean than the probe or "
        f"fine-tuned E5. {MODELS_NOTE} {METRIC_NOTE} Panels in a row share the horizontal scale."))
    fig.legend(handles=[_dot(color=style.ANSWER_COLOR, label="Higher with answers"),
                        _dot(color=style.PROBE_COLOR, label="Lower than the probe"),
                        _dot(color=style.TUNED_COLOR, label="Lower than fine-tuned E5")],
               loc="outside lower center", ncol=3, fontsize=7.5)
    yield fig, name, caption


# -------------------------------------------------------------- gain over structured inputs


def score_with_answers(medians):
    """Move from the structured score towards 1. Position shows level, gain and what remains."""
    data = medians[medians.representation.eq(paired_effects.ANSWERS)]
    if data.empty:
        return
    from study.group_b_views import with_family

    data = with_family(data).assign(after=lambda t: t.baseline + t.raw_gain)
    table = data.groupby(["dataset_id", "task_family"], as_index=False).agg(
        before=("baseline", "mean"), after=("after", "mean"), gain=("raw_gain", "mean"),
        closed=("headroom_share", "mean"))
    _, _, names = ordered_datasets(table.dataset_id)
    families = _families(table)
    fig, axes = plt.subplots(1, len(families), squeeze=False, figsize=(style.PAPER_SPAN, 2.85))
    fig.set_layout_engine("constrained", wspace=.06)
    for ax, family in zip(axes[0], families):
        part = table[table.task_family.eq(family)].sort_values("gain", ascending=False)
        y = np.arange(len(part))
        shade_rows(ax, len(part), start=0)
        ax.hlines(y, part.before, part.after, color=style.ANSWER_COLOR, lw=2.2, alpha=.45, zorder=2)
        ax.scatter(part.before, y, s=22, color=RULE, edgecolors="white", linewidths=.5, zorder=3)
        ax.scatter(part.after, y, s=26, color=style.ANSWER_COLOR, edgecolors="white", linewidths=.5, zorder=4)
        # Reserve a fixed print width so changing the plot width cannot merge the two columns.
        for dx, title, values, color in ((33, "Gain", part.gain.map(_signed), INK),
                                         (66, "Closed", part.closed.map("{:.0%}".format), MUTED)):
            column = offset_copy(ax.get_yaxis_transform(), fig=fig, x=dx, units="points")
            ax.text(1, -.8, title, transform=column, fontsize=7, ha="right", fontweight="bold", color=INK)
            for i, value in enumerate(values):
                ax.text(1, i, value, transform=column, va="center", ha="right", fontsize=7.5, color=color)
        _names(ax, part.dataset_id, names)
        ax.set_xlim(min(.5 if family == "classification" else 0, part.before.min() - .03), 1.005)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        layout.light_grid(ax)
        ax.set_title(family.title(), fontsize=8.5)
        ax.set_xlabel(f"Held-out {UNIT[family]}")
    fig.legend(handles=[_dot(color=RULE, label="Structured inputs"),
                        _dot(color=style.ANSWER_COLOR, label="Structured inputs and answers")],
               loc="outside lower center", ncol=2, fontsize=7.5)
    yield fig, "b1_score_with_answers", (
        "Held-out score before and after adding the separate and joint answers to the structured columns and "
        "text availability flags. Dots average the four tabular predictors over five folds. Columns give the "
        "gain and the share of the distance to a perfect score of 1 that it closes, averaged over predictors. "
        f"{MODELS_NOTE} {METRIC_NOTE} The classification axis starts at chance (0.5).")


# --------------------------------------------------------------------------- label budgets

BUDGET_INPUTS = {
    "decision/both/median": ("Answers", style.ANSWER_COLOR, "o", "-"),
    "frozen/e5_small_v2/per_column32": ("Frozen E5", style.FROZEN_COLOR, "D", "-"),
    "probe/e5_small_v2/per_column": ("Probe on frozen E5", style.PROBE_COLOR, "s", "--"),
    "structured": ("No text", RULE, "^", ":"),
}


def _budget_ticks(ax, sizes):
    ax.set_xticks(np.log2(sizes), [f"{s // 1024}k" if s >= 1024 else str(s) for s in sizes], fontsize=7)


def learning_curves(scores, sizes, *, sensitivity=None):
    """Absolute scores above, paired differences below, on identical draws and test rows."""
    if scores.empty:
        return
    from study.group_b_views import _bootstrap

    data = scores[scores.training_size.isin(sizes)]
    families = _families(data)
    fig, axes = plt.subplots(2, len(families), squeeze=False, sharex=True, figsize=(style.PAPER_SPAN, 3.9),
                             height_ratios=[1.35, 1])
    compare = sensitivity is not None and not sensitivity.empty
    sensitivity_style = dict(color=INK, ls=":", lw=1.2, marker="o", ms=3, mfc="white", mew=.8)
    x = np.log2(sizes)
    for j, family in enumerate(families):
        top, bottom = axes[:, j]
        part = data[data.task_family.eq(family)]
        wide = part.pivot(index=["dataset_id", "input"], columns="training_size", values="score")
        for key, (_, color, marker, line) in BUDGET_INPUTS.items():
            top.plot(x, wide.xs(key, level="input").mean(), color=color, ls=line, marker=marker, ms=4, lw=1.5,
                     mec="white", mew=.4)
        for k, key in enumerate(list(BUDGET_INPUTS)[1:3]):
            label, color, marker, line = BUDGET_INPUTS[key]
            gap = wide.xs("decision/both/median", level="input") - wide.xs(key, level="input")
            bounds = np.array([_bootstrap(gap[s]) for s in sizes])
            where = x + (-.07 if not k else .07)
            bottom.vlines(where, bounds[:, 0], bounds[:, 1], color=color, lw=1.1, alpha=.7)
            bottom.plot(where, gap.mean(), color=color, ls=line, marker=marker, ms=4, lw=1.5, mec="white", mew=.4)
        if compare:
            reduced = sensitivity.loc[sensitivity.task_family.eq(family)
                                      & sensitivity.control.eq(label_budgets.REFERENCE)]
            reduced = reduced.set_index("training_size").reindex(sizes)
            if (not reduced.datasets.eq(part.dataset_id.nunique()).all()
                    or not np.isfinite(reduced.without_linear).all()):
                raise ValueError("The reduced panel must cover the same datasets and budgets")
            bottom.plot(x, reduced.without_linear, **sensitivity_style)
        _zero(bottom, "y")
        for ax in (top, bottom):
            ax.tick_params(labelsize=7)
            layout.light_grid(ax, axis="y")
        _budget_ticks(bottom, sizes)
        top.set_title(f"{family.title()} · {part.dataset_id.nunique()} datasets", fontsize=8.5)
        top.set_ylabel(f"Mean {UNIT[family]}")
        bottom.set_ylabel(f"Answers minus\nalternative ({UNIT[family]})")
        bottom.set_xlabel("Labelled training rows")
    handles = [Line2D([], [], color=c, ls=ls, marker=m, ms=4, lw=1.5, mec="white", mew=.4, label=label)
               for label, c, m, ls in BUDGET_INPUTS.values()]
    check = ""
    if compare:
        handles.append(Line2D([], [], **sensitivity_style, label="E5 gap, no linear fit"))
        check = (" Hollow circles repeat the difference against frozen E5 without logistic regression or ridge, "
                 "using the same datasets and draws.")
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=7,
               columnspacing=1.3, handlelength=1.7, handletextpad=.5)
    yield fig, "b5_learning_curves", (
        "Upper panels show the mean held-out score when the tabular predictor trains on a sample of the "
        "labelled rows. Every input includes the structured columns. Lower panels show the paired difference "
        "between answers and each text alternative on the same draws and test rows, with 95% intervals from "
        "resampling datasets. Scores are averaged over draws, the four predictors and then datasets."
        f"{check} {MODELS_NOTE} {METRIC_NOTE} A k denotes 1,024 rows. The horizontal axis is logarithmic.")


def advantage_by_dataset(scores):
    """Where the average hides a dataset on which the embedding catches up, or leads throughout."""
    if scores.empty:
        return
    table = label_budgets.advantage_table(scores)
    _, _, names = ordered_datasets(table.dataset_id)
    families = _families(table)
    sizes = sorted(table.training_size.unique())
    fig, axes = plt.subplots(len(families), 1, squeeze=False, figsize=(style.PAPER_SPAN, 4.7))
    for ax, family in zip(axes[:, 0], families):
        part = table[table.task_family.eq(family)]
        wide = part.pivot(index="dataset_id", columns="training_size", values="advantage").reindex(columns=sizes)
        at = max(s for s in sizes if wide[s].notna().all())
        wide = wide.sort_values(at, ascending=False)
        limit = .1 if family == "classification" else .2
        image = ax.imshow(wide, cmap=style.EFFECT_CMAP, vmin=-limit, vmax=limit, aspect="auto")
        ax.set_facecolor("white")
        for (i, j), value in np.ndenumerate(wide.to_numpy()):
            if np.isfinite(value):
                rgb = image.cmap(image.norm(value))[:3]
                dark = np.dot(rgb, [.2126, .7152, .0722]) < .5
                ax.text(j, i, _signed(value, 2 if abs(value) >= .0995 else 3).replace("0.", "."), ha="center",
                        va="center", fontsize=7, color="white" if dark else style.TEXT_COLOR)
        ax.axvline(sizes.index(at) + .5, color="white", lw=3)
        ax.set_xticks(range(len(sizes)), [f"{s:,}" for s in sizes])
        ax.set_yticks(range(len(wide)), [names[d] for d in wide.index])
        ax.tick_params(length=0, labelsize=7.5)
        ax.spines[:].set_visible(False)
        ax.set_title(f"{family.title()} · change in {UNIT[family]}", fontsize=8.5)
        bar = fig.colorbar(image, ax=ax, shrink=.75, aspect=16, pad=.015, extend="both", ticks=[-limit, 0, limit])
        bar.ax.tick_params(labelsize=7, length=2)
        bar.outline.set_visible(False)
    axes[-1, 0].set_xlabel("Labelled training rows")
    yield fig, "b5_advantage_by_dataset", (
        "Score with answers minus score with frozen E5-small on the same draws and test rows, averaged over the "
        "four tabular predictors. Green favours the answers and brown the embedding. Colours saturate at "
        f"±0.1 AUC and ±0.2 R². {MODELS_NOTE} Rows follow the difference at 2,048 labels. Budgets above 2,048 "
        "exist only for the seven tables with enough training rows. Blank cells are not part of the design.")


# ----------------------------------------------------------------- what predicts the gain

PROPERTY_LABELS = {
    "discrimination": "Separates the outcomes", "validity": "Follows reversed meaning",
    "option_order": "Change with option order", "calibration": "Calibration error",
    "field_order": "Change with field order", "stability": "Change with wording",
}
RULE_LABELS = {"discrimination": "Best separation on this dataset (uses labels)",
               "other_datasets": "Best mean rank on other datasets",
               "stability": "Most stable under rewording"}
START_STYLE = {"B1": ("No text", RULE, "^"), "B2": ("Frozen E5", style.FROZEN_COLOR, "o"),
               "B3": ("Fine-tuned E5", style.TUNED_COLOR, "D")}


def _start_dots(ax, table, key, order, value):
    shade_rows(ax, len(order), start=0)
    for offset, (start, (_, color, marker)) in zip((-.24, 0, .24), START_STYLE.items()):
        rows = table[table.start.eq(start)].set_index(key).reindex(order)
        y = np.arange(len(order)) + offset
        ax.hlines(y, rows.low, rows.high, color=color, lw=1.1, alpha=.75, zorder=2)
        ax.scatter(rows[value], y, color=color, marker=marker, s=20, edgecolors="white", linewidths=.4, zorder=3)
    ax.set_ylim(len(order) - .5, -.5)
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.tick_params(axis="x", labelsize=7)
    ax.spines["left"].set_visible(False)
    layout.light_grid(ax)


def behaviour_and_gain(links, rules):
    """Separate a correlate of the gain from a usable rule for choosing a model."""
    if links.empty or rules.empty:
        return
    order = [p for p in PROPERTY_LABELS if p in set(links.property)]
    chosen = [r for r in RULE_LABELS if r in set(rules.rule)]
    families = [family for family in style.TASK_FAMILIES if family in set(links.family)]
    fig = plt.figure(figsize=(style.PAPER_SPAN, 4.35), layout="constrained")
    grid = fig.add_gridspec(2, len(families), height_ratios=[len(order), len(chosen)])
    for col, family in enumerate(families):
        ax = fig.add_subplot(grid[0, col])
        data = links[links.family.eq(family)]
        _start_dots(ax, data, "property", order, "rho")
        counts = data.groupby("property").datasets.first()
        ax.set_yticks(range(len(order)), [PROPERTY_LABELS[p] for p in order] if col == 0 else [])
        _zero(ax)
        ax.set_xlim(-1, 1)
        ax.set_xticks([-1, -.5, 0, .5, 1])
        for i, prop in enumerate(order):
            count = counts.get(prop)
            ax.text(1.02, i, str(int(count)) if count else "–", va="center", ha="left",
                    fontsize=7, color=MUTED, transform=ax.get_yaxis_transform())
        ax.set_xlabel("Rank correlation with gain")
        ax.set_title(f"{'a' if col == 0 else 'b'}   {family.title()}", fontsize=8.5)
    right = fig.add_subplot(grid[1, :])
    _start_dots(right, rules, "rule", chosen, "share")
    right.set_yticks(range(len(chosen)), [RULE_LABELS[r] for r in chosen])
    chance = rules.chance.iloc[0]
    right.axvline(chance, color=INK, lw=.9, ls=":", zorder=1)
    right.set_xlim(0, 1)
    right.xaxis.set_major_formatter("{x:.0%}")
    right.set_xlabel("Share of choices in the top four by gain")
    right.set_title("c   Model selection across all datasets", fontsize=8.5)
    fig.legend(handles=[_dot(marker=m, color=c, label=label) for label, c, m in START_STYLE.values()],
               title="Answers added to", title_fontsize=7.5, loc="outside lower center", ncol=3, fontsize=7.5)
    yield fig, "b6_behaviour_and_gain", (
        "Panels a and b give Spearman correlations across the 16 models within a dataset and predictor, "
        "averaged first over predictors and then datasets. Numbers on the right count eligible datasets. "
        "Separation uses AUC or rank correlation with the outcome. Larger changes mean greater sensitivity. "
        "Panel c gives the frequency of selecting a top-four model across 72 dataset–predictor pairs. "
        "Ties share credit. The dotted line marks uniform random choice. Bars give 95% dataset bootstrap intervals.")


# --------------------------------------------------------------------- where to spend calls


def _field_policy(columns):
    order = ["random", "shortest", "ridge"]
    return {f: columns[columns.family.eq(f)].set_index("strategy").loc[order] for f in style.TASK_FAMILIES}


def call_allocation(columns, budgets, *, view="joint"):
    """Two ways to ask fewer questions: skip one field, or skip rows."""
    if columns.empty or budgets.empty:
        return
    fields = _field_policy(columns)
    labels = {"random": "Random", "shortest": "Shortest text", "ridge": "Learned"}
    lines = {"ridge": ("Learned", INK, "o", "-"),
             "coverage": ("Most rows per call", style.WINDOW_COLOR, "s", "--"),
             "random": ("Random", RULE, "^", ":")}
    fig, axes = plt.subplots(2, 2, figsize=(style.PAPER_SPAN, 3.5), width_ratios=[1, 1.55])
    for i, family in enumerate(style.TASK_FAMILIES):
        ax, curve = axes[i]
        part = fields[family]
        y = np.arange(len(part))
        colors = [{"random": RULE, "shortest": style.MISSING_COLOR, "ridge": INK}[k] for k in part.index]
        ax.barh(y, part.score_lost, height=.56, color=colors)
        for k, value in enumerate(part.score_lost):
            ax.text(value, k, f" {value:.4f}", va="center", fontsize=7.5, color=INK)
        ax.set_yticks(y, [labels[k] for k in part.index])
        ax.set_ylim(len(part) - .45, -.55)
        ax.set_xlim(0, part.score_lost.max() * 1.32)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(axis="y", length=0, labelsize=7.5)
        ax.tick_params(axis="x", labelsize=7)
        ax.spines["left"].set_visible(False)
        layout.light_grid(ax)
        ax.set_xlabel(f"{UNIT[family]} lost")
        rows = budgets[budgets.family.eq(family) & budgets["view"].eq(view)]
        for key, (_, color, marker, line) in lines.items():
            r = rows[rows.strategy.eq(key)].sort_values("budget")
            curve.plot(r.budget, r.gain, color=color, marker=marker, ls=line, ms=4, lw=1.5, mec="white", mew=.4)
        curve.set_xticks([0, 10, 25, 50, 75, 100])
        curve.xaxis.set_major_formatter("{x:.0f}%")
        curve.set_ylim(0, None)
        curve.yaxis.set_major_locator(MaxNLocator(4))
        curve.tick_params(labelsize=7)
        layout.light_grid(curve, axis="y")
        curve.set_ylabel(f"Gain in {UNIT[family]}")
        curve.set_xlabel("New requests allowed")
        ax.set_title(f"{'ac'[i]}   {family.title()}: skip a field", fontsize=8.5)
        curve.set_title(f"{'bd'[i]}   {family.title()}: ask about some rows", fontsize=8.5)
    fig.legend(handles=[Line2D([], [], color=c, marker=m, ls=ls, ms=4, lw=1.5, mec="white", mew=.4, label=label)
                        for label, c, m, ls in lines.values()], loc="outside lower right", ncol=3, fontsize=7.5)
    counts = {f: int(p.datasets.iloc[0]) for f, p in fields.items()}
    yield fig, "b6_call_allocation", (
        "(a, c) Score lost when the answers for one text field are left out and the predictor is refitted. The "
        "omitted field is random, the one with the shortest text or the one a ridge regression trained on the "
        f"other datasets expects to matter least ({counts['classification']} classification and "
        f"{counts['regression']} regression datasets with several fields). (b, d) Gain over structured inputs "
        "when only part of the new joint requests in a test fold may be sent and other rows keep the structured "
        "prediction. The learned order comes from a ridge regression trained on the other datasets of the task "
        "family. Coverage favours requests shared by many rows. Random averages 100 orders. Answers for the "
        "training rows are already available. Means weight models, predictors, folds and datasets equally "
        "(nine datasets per family).")


# --------------------------------------------------------------- statements beside the figures


def _interval_text(row, unit):
    return f"{_signed(row['mean'])} {unit} [{_signed(row.low)}, {_signed(row.high)}]"


def describe_effect(label, effects, *, value="value"):
    """Print the mean change per task family, its interval over datasets and the direction count."""
    from study.notebook_views.group_b import reading

    table = paired_effects.summary(effects, value=value)
    parts = [f"{_interval_text(r, UNIT[r.task_family])} on {r.task_family}" for _, r in table.iterrows()]
    reading(f"**{label}** Mean change {' and '.join(parts)}. The score rises on {int(table.improved.sum())} of "
            f"{int(table.datasets.sum())} datasets. Brackets give 95% intervals over datasets.")
    return table.assign(comparison=label)


def describe_curves(scores):
    """State the advantage at the smallest and largest budget that every dataset reaches."""
    from study.notebook_views.group_b import reading

    table = label_budgets.advantage_table(scores)
    counts = table.groupby("training_size").dataset_id.nunique()
    common = counts.index[counts.eq(counts.max())]
    for size in (min(common), max(common)):
        part = table[table.training_size.eq(size)]
        means = part.groupby("task_family").advantage.mean()
        reading(f"With **{size:,} labelled rows** the answers score {_signed(means['classification'])} AUC and "
                f"{_signed(means['regression'])} R² relative to frozen E5-small. They lead on "
                f"{int(part.advantage.gt(0).sum())} of {len(part)} datasets.")


def describe_rules(links, rules):
    """Separate what correlates with the gain from what identifies a good model."""
    from study.notebook_views.group_b import reading

    if links.empty or rules.empty:
        return
    for family, part in links.groupby("family"):
        ranges = part.groupby("property").rho.agg(["min", "max"])
        labels = []
        for prop, label in (("discrimination", "outcome separation"), ("stability", "change under rewording")):
            if prop in ranges.index:
                row = ranges.loc[prop]
                labels.append(f"{row['min']:+.2f} to {row['max']:+.2f} for {label}")
        if labels:
            reading(f"**{family.title()}.** Across the three starting inputs the mean rank correlation "
                    f"with gain ranges from {' and from '.join(labels)}.")
    share = rules.groupby("rule").share.agg(["min", "max"])
    for rule, label in (("discrimination", "the best separation on the dataset itself, which needs its labels,"),
                        ("other_datasets", "the best mean rank on other datasets for the same predictor"),
                        ("stability", "the smallest change under rewording")):
        reading(f"Choosing the model with {label} finds one of the four most useful models in "
                f"{share.loc[rule, 'min']:.0%} to {share.loc[rule, 'max']:.0%} of the cases. "
                f"Random choice would succeed in {rules.chance.iloc[0]:.0%}.")


def describe_allocation(budgets, *, budget=25, view="joint"):
    """The primary exploratory contrast of the row replay, for both task families."""
    from study.notebook_views.group_b import reading

    rows = budgets[budgets["view"].eq(view) & budgets.strategy.eq("ridge") & budgets.budget.eq(budget)]
    for row in rows.itertuples():
        layout_name = "joint" if view == "joint" else "joint and per-field"
        reading(f"With {budget}% of new {layout_name} requests in {row.family}, the learned order changes the score by "
                f"{_signed(row.over_random)} {UNIT[row.family]} "
                f"[{_signed(row.over_random_low)}, {_signed(row.over_random_high)}] relative to a random order.")
