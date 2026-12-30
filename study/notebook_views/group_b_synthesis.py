"""B synthesis figures (B/B_synthesis): every Group B experiment combined on its declared estimands.

Inputs come from `group_b_views` (ladder summaries, per-dataset gains, win/tie/loss counts, arm
ranks, B6 properties, B5 curves, compute costs). Each function yields ``(figure, name, caption)``
and nothing for an empty table, so the notebook shows a waiting state instead of an empty axes.

Decision features and reference inputs are compared on the same held-out rows.
Individual models use the B1 score over the common eligible datasets. In the
representation comparison each predictor keeps its own eligible set and every
decision input is summarised by the median over the complete cohort.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from decisionlift.reporting import layout, style
from study.notebook_views.group_b import (
    LETTERS,
    MARKERS,
    PREDICTORS,
    _label,
    _matrix,
    _side_value,
    _zero,
    arm_label,
    color_of,
    gain_forest,
    normalized_score_forest,
    ordered_datasets,
    reading,
    shade_rows,
)
from study.notebook_views.when_text_helps import PROPERTY_LABELS

SHORT = {"decision/per_column/median": "Per column", "decision/joint/median": "Joint",
         "decision/both/median": "Both", "decision+frozen/both/median": "Both + E5-small",
         "decision+tar/both/median": "Both + fine-tuned E5",
         "frozen/e5_small_v2/per_column32": "E5-small", "frozen/e5_large_v2/per_column32": "E5-large",
         "frozen/qwen3_embedding_0_6b/per_column32": "Qwen3-Emb-0.6B",
         "probe/e5_small_v2/per_column": "Classifier on E5-small", "tar/e5_small_v2_tar/per_column32": "TAR E5-small",
         "baseline": "No text"}


def short_label(arm: str) -> str:
    if arm in SHORT:
        return SHORT[arm]
    if arm.startswith("native/"):
        return style.PREDICTOR_LABELS.get(arm.split("/", 1)[1], arm)
    return _label(arm).replace(" (median model)", "")


def _ladder_rows(summary):
    from study.group_b_views import LADDER

    present = set(summary.representation)
    rows = [r for r in LADDER if r in present]
    rows += sorted(r for r in present if r.startswith("native/"))
    separators = [i for i in range(1, len(rows))
                  if rows[i].split("/")[0] != rows[i - 1].split("/")[0]]
    return rows, separators


def headline_ladder(summary, arms, *, name, what):
    """Compare the same inputs within each predictor at a shared scale."""
    if summary is None or summary.empty:
        return
    data = summary[summary.representation.isin(arms)]
    if "task_family" in data:
        data = data[data.task_family.eq("all")]
    models = [m for m in PREDICTORS if m in set(data.model_id)]
    rows = [a for a in arms if a in set(data.representation) and not a.startswith("native/")]
    if not models or not rows:
        return
    labels = {"decision/both/median": "Decision features", "decision+frozen/both/median": "Frozen E5 + answers",
              "decision+tar/both/median": "Fine-tuned E5 + answers",
              "frozen/e5_small_v2/per_column32": "Frozen E5", "tar/e5_small_v2_tar/per_column32": "Fine-tuned E5"}
    fig, axes = plt.subplots(1, len(models), sharey=True, sharex=True, squeeze=False, layout="constrained",
                             figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.24 + .38 * len(rows))))
    for ax, model in zip(axes[0], models):
        part = data[data.model_id.eq(model)].set_index("representation").reindex(rows)
        shade_rows(ax, len(rows), start=0)
        for i, row in enumerate(part.itertuples()):
            if not np.isfinite(row.mean_headroom_share):
                continue
            color = style.MODE_COLORS["both"] if rows[i].startswith("decision") else style.PREDICTOR_INK
            ax.hlines(i + .16, row.share_ci_low, row.share_ci_high, color=color, alpha=.72, lw=1.3)
            ax.scatter(row.mean_headroom_share, i + .16, s=22, color=color, linewidths=.5,
                       edgecolors="white", zorder=3)
            ax.text(row.mean_headroom_share, i - .19, f"{row.mean_headroom_share:.1%}",
                    fontsize=7.1, color=color, va="center", ha="center")
        counts = part["headroom_datasets" if "headroom_datasets" in part else "datasets"].dropna()
        subtitle = f"{int(counts.min())} datasets" if counts.nunique() == 1 else "Coverage varies"
        title = style.PREDICTOR_LABELS.get(model, model)
        ax.set_title(f"{title}\n{subtitle}", fontsize=7.8)
        ax.tick_params(length=0, labelsize=7.2)
        ax.set_yticks(range(len(rows)), [labels.get(a, arm_label(a)) for a in rows], fontsize=7.4)
        ax.set_ylim(len(rows) - .5, -.5)
        ax.axvline(0, color=style.NON_TEXT_COLOR, lw=.5, zorder=0)
        ax.spines["left"].set_visible(False)
        layout.light_grid(ax)
    lower = data.share_ci_low.min()
    upper = data.share_ci_high.max()
    axes[0, 0].set_xlim(min(-.02, lower - .08), max(1.02, upper + .08))
    axes[0, 0].xaxis.set_major_formatter("{x:.0%}")
    fig.supxlabel("Share of the gap to a perfect score closed by adding text", fontsize=8)
    yield fig, name, (
        f"{what}. Each column keeps the tabular predictor fixed. Dots show mean gains divided within "
        "each dataset by the gap between the structured baseline and 1. Lines give 95% bootstrap "
        "intervals across datasets. Green rows use decision features, with the median over all decision "
        "models computed separately for each dataset and predictor. Grey rows use other representations. "
        "Every positive gap counts. A perfect baseline leaves only the raw change.")


def describe_reference_gains(summary):
    """Contrast the same tabular predictor with and without added decisions."""
    rows = summary.loc[summary.task_family.eq("all") & summary.model_id.isin(PREDICTORS)]
    if rows.empty:
        return
    scores = rows.pivot(index="model_id", columns="representation", values="mean_headroom_share")
    main = "decision/both/median"
    if main not in scores or scores[main].isna().any():
        return
    scores = scores.reindex(PREDICTORS)
    if scores[main].isna().any():
        return
    notes = [f"With both views the typical decision model closes **{scores[main].min():.1%} to "
             f"{scores[main].max():.1%}** of the remaining gap, depending on the predictor."]
    for reference, combined, label in [
        ("frozen/e5_small_v2/per_column32", "decision+frozen/both/median", "frozen E5-small"),
        ("tar/e5_small_v2_tar/per_column32", "decision+tar/both/median", "fine-tuned E5-small"),
    ]:
        if not {reference, combined} <= set(scores.columns):
            continue
        change = (scores[combined] - scores[reference]) * 100
        if change.notna().all():
            notes.append(f"Adding decisions to {label} changes the share by "
                         f"**{change.min():+.1f} to {change.max():+.1f} percentage points**.")
    reading(" ".join(notes))


def representation_ladder(summary, *, name, what, share=False):
    """Every Group B arm (rows) by predictor: raw gain per task family, or the pooled share."""
    if summary is None or summary.empty:
        return
    rows, separators = _ladder_rows(summary)
    yield from gain_forest(summary, rows, name=name, what=what, share=share, separators=separators)


def normalized_ladder(summary, *, name, what):
    """The ladder on the MulTaBench-style normalised score (no-text baseline as the first row)."""
    if summary is None or summary.empty:
        return
    rows, separators = _ladder_rows(summary)
    if "baseline" in set(summary.representation):
        rows, separators = ["baseline", *rows], [1, *(s + 1 for s in separators)]
    yield from normalized_score_forest(summary, rows, name=name, what=what, separators=separators)


# ------------------------------------------------------------------ per-dataset structure


def dataset_arm_heatmap(matrix, arms, *, name, what):
    """Compare representations on each dataset without losing group or coverage labels."""
    if matrix is None or matrix.empty:
        return
    ids, tasks, names = ordered_datasets(matrix.dataset_id)
    rows = [a for a in arms if a in set(matrix.representation)]
    if not ids or not rows:
        return
    table = matrix.pivot(index="dataset_id", columns="representation", values="value").reindex(
        index=ids, columns=rows)
    if not table.notna().any().any():
        return
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, style.MAX_HEIGHT), layout="constrained")
    _matrix(ax, table.to_numpy(float), limit=1, fmt=".0%")
    labels = {"decision/both/median": "Answers",
              "frozen/e5_small_v2/per_column32": "Frozen E5",
              "decision+frozen/both/median": "Frozen E5\n+ answers",
              "tar/e5_small_v2_tar/per_column32": "Fine-tuned E5",
              "decision+tar/both/median": "Fine-tuned E5\n+ answers"}
    ax.set_xticks(range(len(rows)), [labels.get(a, short_label(a)) for a in rows],
                  rotation=40 if len(rows) > 6 else 0, ha="left" if len(rows) > 6 else "center", fontsize=7.2)
    ax.xaxis.tick_top()
    reduced = np.zeros(table.shape, dtype=bool)
    if "at_ceiling" in matrix:
        reduced = matrix.pivot(index="dataset_id", columns="representation", values="at_ceiling")
        reduced = reduced.reindex(index=ids, columns=rows).fillna(0).to_numpy() > 0
        for (i, j), note in zip(np.ndindex(table.shape), ax.texts, strict=True):
            if reduced[i, j]:
                note.set_text(note.get_text() + "*")
    ax.set_yticks(range(len(ids)), [names[d] for d in ids], fontsize=7.4)
    for position in range(1, len(tasks)):
        if tasks[position] != tasks[position - 1]:
            ax.axhline(position - .5, color="white", lw=1.8)
    ax.set_title("Gap closed by adding text   ·   median across eligible predictors", loc="left",
                 fontsize=8.5, pad=9)
    if reduced.any():
        ax.set_xlabel("* At least one predictor already scored 1", fontsize=7.2, labelpad=5)
    yield fig, name, (
        f"{what}. Each cell gives the median share of the gap to a perfect score closed across eligible "
        "tabular predictors. Teal shows gains and brown shows losses. Decision inputs use the median "
        "over the full model cohort within each predictor. A star marks a perfect baseline excluded "
        "from that cell. A cross means a missing fit or no positive gap. Compare cells within a row.")


def win_tie_loss(counts, arms, *, name, what):
    """Small multiples: per arm (rows) and predictor (columns), datasets won/tied/lost vs no text."""
    if counts is None or counts.empty:
        return
    arms = [a for a in arms if a in set(counts.representation)]
    models = [m for m in PREDICTORS if m in set(counts.model_id)]
    columns = [*models, "median"] if "median" in set(counts.model_id) else models
    if not arms or not columns:
        return
    fig, axes = plt.subplots(1, len(columns), sharey=True, layout="constrained", squeeze=False,
                             figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.25 + 0.24 * len(arms))),
                             gridspec_kw={"width_ratios": [1] * len(models) + [1.25] * (len(columns) - len(models))})
    n_max = int(counts.datasets.max())
    y = np.arange(len(arms))
    for ax, column in zip(axes[0], columns):
        part = counts[counts.model_id.eq(column)].set_index("representation").reindex(arms)
        shade_rows(ax, len(arms), start=0)
        left = np.zeros(len(arms))
        for kind, key in (("win", "wins"), ("tie", "ties"), ("loss", "losses")):
            widths = part[key].fillna(0).to_numpy(float)
            ax.barh(y, widths, left=left, height=0.72, color=style.WTL_COLORS[kind], lw=0)
            if column == "median":
                for yi, (start, width) in enumerate(zip(left, widths)):
                    if width >= 2:
                        ax.text(start + width / 2, yi, f"{width:.0f}", ha="center", va="center", fontsize=6,
                                color="white" if kind != "tie" else style.TEXT_COLOR)
            left += widths
        ax.axvline(n_max / 2, color="white", lw=0.6, ls=":")
        ax.set_xlim(0, n_max)
        ax.set_xticks([0, n_max], ["0", str(n_max)], fontsize=6.5)
        ax.tick_params(axis="y", length=0)
        title = "Median\nover predictors" if column == "median" else style.PREDICTOR_LABELS.get(column, column)
        ax.set_title(title, loc="left", fontsize=6.8, fontweight="semibold" if column == "median" else "normal")
        for spine in ("left",):
            ax.spines[spine].set_visible(False)
    axes[0, 0].set_yticks(y, [short_label(a) for a in arms], fontsize=7)
    for tick, arm in zip(axes[0, 0].get_yticklabels(), arms):
        tick.set_color(color_of(arm))
    axes[0, 0].set_ylim(len(arms) - 0.5, -0.5)
    axes[0, 0].set_xlabel("datasets", fontsize=6.5, labelpad=1)
    handles = [Patch(color=style.WTL_COLORS[k], label=label) for k, label in
               (("win", "Gain > 0.001 (win)"), ("tie", "|gain| ≤ 0.001 (tie)"), ("loss", "Gain < −0.001 (loss)"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7)
    yield fig, name, (
        f"{what}: number of datasets (out of up to {n_max}) on which each arm's five-fold mean headline "
        "score beats (green), ties (grey; |gain| ≤ 0.001, fixed before results) or trails (red) the same "
        "predictor without text, per predictor and — last column, with counts — for the per-dataset "
        "median gain over the four predictors (native systems: their one comparison with the median "
        "no-text baseline). Only the sign of the raw ROC-AUC, macro AUC or R² gain is used, so "
        "classification and regression datasets are counted together. The dotted line marks half of "
        "the datasets. Descriptive; decision rows use the median over the complete decision-model cohort.")


def rank_stability(ranks, tau, arms, *, name, what):
    """Bump chart: rank of every arm within each predictor (pooled mean headroom share)."""
    if ranks is None or ranks.empty:
        return
    arms = [a for a in arms if a in set(ranks.representation)]
    models = [m for m in PREDICTORS if m in set(ranks.model_id)]
    table = ranks.pivot_table(index="representation", columns="model_id", values="rank").reindex(
        index=arms, columns=models)
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.3 + 0.22 * len(arms))),
                           layout="constrained")
    x = np.arange(len(models))
    order = table.mean(axis=1).sort_values().index
    for arm in order:
        values = table.loc[arm].to_numpy(float)
        color = color_of(arm)
        ax.plot(x, values, color=color, lw=1.5, alpha=0.85, zorder=2)
        for xi, (model, v) in enumerate(zip(models, values)):
            ax.scatter(xi, v, marker=MARKERS[model], s=26, color=color, edgecolors="white", linewidths=0.5,
                       zorder=3)
        ax.annotate(short_label(arm), (x[-1], values[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=7, color=color)
        ax.annotate(f"{np.nanmean(values):.1f}", (x[0], values[0]), xytext=(-8, 0), textcoords="offset points",
                    va="center", ha="right", fontsize=6.5, color=color)
    ax.set_xticks(x, [style.PREDICTOR_LABELS.get(m, m) for m in models], fontsize=7)
    ax.set_yticks(range(1, len(arms) + 1))
    ax.set_ylim(len(arms) + 0.6, 0.4)
    ax.set_xlim(-0.6, len(models) - 0.2)
    ax.set_ylabel("Rank of the arm within the predictor (1 = largest gain)", fontsize=7)
    ax.tick_params(axis="y", labelsize=6.5)
    layout.light_grid(ax, axis="y")
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    if tau is not None and not tau.empty:
        values = tau.tau_b.to_numpy(float)
        ax.set_title(f"Kendall τ_b between predictors' arm orderings: median {np.nanmedian(values):.2f} "
                     f"(range {np.nanmin(values):.2f} to {np.nanmax(values):.2f}, {len(values)} pairs)",
                     loc="left", fontsize=8)
    yield fig, name, (
        f"{what}: rank of each arm within each predictor (columns) by its equal-dataset mean share of "
        "the no-text headroom gained over all datasets (1 = largest; ties share the mean rank); one line "
        "per arm in its representation colour, labelled on the right, with its mean rank over predictors "
        "on the left; marker shape gives the predictor. Flat, parallel lines mean the predictors agree on "
        "the ordering of representations. The title summarises Kendall τ_b between every pair of "
        "predictors' orderings (analysis plan: ranking stability). Native systems share no predictor and "
        "are omitted; decision rows use the median over the complete decision-model cohort.")


def win_rate_matrix(pairwise, *, name, what):
    """Fold-level win rate of each row arm against each column arm, predictors pooled."""
    if pairwise is None or pairwise.empty:
        return
    from study.group_b_views import MAIN_ARMS

    arms = [a for a in MAIN_ARMS if a in set(pairwise.learner) | set(pairwise.versus)]
    table = pairwise.pivot_table(index="learner", columns="versus", values="win_rate").reindex(
        index=arms, columns=arms)
    fig, ax = plt.subplots(figsize=(style.WIDTH_HALF, 3.0), layout="constrained")
    image = ax.imshow(table.to_numpy(float), cmap=style.AGREEMENT_DIVERGING, vmin=0, vmax=1)
    for (i, j), value in np.ndenumerate(table.to_numpy(float)):
        if np.isfinite(value):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(value - 0.5) > 0.3 else style.TEXT_COLOR)
    short = [short_label(a) for a in arms]
    ax.set_xticks(range(len(arms)), short, rotation=50, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(arms)), short, fontsize=6.5)
    for tick, arm in zip([*ax.get_xticklabels()], arms):
        tick.set_color(color_of(arm))
    for tick, arm in zip([*ax.get_yticklabels()], arms):
        tick.set_color(color_of(arm))
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("… against this arm", fontsize=7)
    ax.set_ylabel("Share of folds this arm wins …", fontsize=7)
    bar = fig.colorbar(image, ax=ax, shrink=0.75)
    bar.set_label("Row arm's fold win rate", fontsize=7)
    bar.ax.tick_params(labelsize=6)
    cells = int(pairwise.fold_cells.max())
    yield fig, name, (
        f"{what}: share of (dataset, predictor, outer fold) cells, up to {cells}, on which the row arm's "
        "headline score exceeds the column arm's (same predictor, same fold; ties count as not won); "
        "blue above 0.5, red below. Decision rows use the per-fold median over the complete decision-model "
        "cohort; the frozen, classifier and TAR arms use E5-small per column. Descriptive; intervals "
        "(dataset-cluster bootstrap) are in the printed table.")


# --------------------------------------------------------- B6 and B5 summaries, compute


def where_text_helps(shares, associations, *, name, what, representation="decision/both/median"):
    """B6 moderators across predictors and two example rule inputs against gain per dataset."""
    if shares is None or shares.empty:
        return
    assoc = None
    if associations is not None and not associations.empty and {"outcome", "task_family"} <= set(associations):
        assoc = associations[associations.representation.eq(representation)
                             & associations.task_family.eq("all") & associations.outcome.eq("headroom_share")]
        assoc = assoc[assoc.spearman_rho.notna()]
    has_assoc = assoc is not None and not assoc.empty
    scatters = [c for c in ("log10_median_text_chars", "decision_redundancy_r2") if c in shares]
    if not has_assoc and not scatters:
        return
    fig = plt.figure(figsize=(style.WIDTH_FULL, 3.4), layout="constrained")
    widths = ([1.45] if has_assoc else []) + [1] * len(scatters)
    grid = fig.add_gridspec(1, len(widths), width_ratios=widths)
    letter = iter(LETTERS)
    if has_assoc:
        ax = fig.add_subplot(grid[0])
        stats = assoc.groupby("property").agg(rho=("spearman_rho", "median"), low=("spearman_rho", "min"),
                                              high=("spearman_rho", "max"), q=("q_value_bh", "min"))
        stats = stats.sort_values("rho")
        y = np.arange(len(stats))
        shade_rows(ax, len(stats), start=0)
        colors = [style.DIRECTION_COLORS["higher"] if r > 0 else style.DIRECTION_COLORS["lower"] for r in stats.rho]
        ax.hlines(y, stats.low, stats.high, colors=colors, lw=1.0, alpha=0.6)
        significant = stats.q.le(0.10).to_numpy()
        ax.scatter(stats.rho[significant], y[significant], s=26, c=np.array(colors)[significant], zorder=3)
        ax.scatter(stats.rho[~significant], y[~significant], s=26, facecolors="white",
                   edgecolors=np.array(colors)[~significant], linewidths=0.9, zorder=3)
        ax.set_yticks(y, [PROPERTY_LABELS.get(p, p.replace("_", " ")) for p in stats.index], fontsize=6.5)
        if "role" in assoc:
            primary = set(assoc.loc[assoc.role.eq("primary"), "property"])
            for tick, prop in zip(ax.get_yticklabels(), stats.index):
                if prop in primary:
                    tick.set_fontweight("bold")
        ax.tick_params(axis="y", length=0)
        ax.axvline(0, color=style.MEDIAN_COLOR, lw=0.7)
        ax.set_xlim(-1, 1)
        layout.light_grid(ax)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.set_xlabel("Spearman ρ with headroom share gained\n(dot: median over predictors; line: range)",
                      fontsize=7)
        ax.set_title(f"{next(letter)}  Dataset properties", loc="left", fontsize=8)
    labels = {"log10_median_text_chars": ("Characters\n(log scale)", True),
              "decision_redundancy_r2": ("R² from non-text\ncolumns", False)}
    for k, column in enumerate(scatters):
        ax = fig.add_subplot(grid[int(has_assoc) + k], sharey=fig.axes[-1] if k else None)
        colors = [style.TASK_COLORS[t] for t in shares.task_type]
        x = 10 ** shares[column] if labels[column][1] else shares[column]
        ax.vlines(x, shares.low, shares.high, colors=colors, lw=0.6, alpha=0.5)
        ax.scatter(x, shares.value, s=18, c=colors, zorder=3, linewidths=0.3, edgecolors="white")
        if labels[column][1]:
            ax.set_xscale("log")
        _zero(ax, "y")
        layout.light_grid(ax, axis="both")
        ax.tick_params(labelsize=6.5)
        ax.set_xlabel(labels[column][0], fontsize=7)
        if k == 0:
            ax.set_ylabel("Median headroom share gained", fontsize=7)
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_title(f"{next(letter)}  {'Text length' if labels[column][1] else 'Redundancy'}", loc="left",
                     fontsize=8)
    handles = layout.task_handles(marker=True)
    if has_assoc:
        handles += [Line2D([], [], ls="none", marker="o", ms=4, color=style.MEDIAN_COLOR, label="BH q ≤ 0.10"),
                    Line2D([], [], ls="none", marker="o", ms=4, mfc="white", mec=style.MEDIAN_COLOR,
                           label="Other estimates")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False, fontsize=7)
    caption = [f"{what} (B6). Gain is the share of the no-text headroom recovered by the median "
               "decision model's both-view features. Dots show medians across predictors and lines show their range."]
    if has_assoc:
        caption.append("Dataset properties show Spearman correlations with gain across datasets. "
                       "Bold labels mark primary tests. A filled dot means at least one predictor has "
                       "Benjamini–Hochberg q ≤ 0.10, adjusted separately for primary and exploratory tests. "
                       "Baseline headroom uses test labels and divides the gain, so its correlation is descriptive.")
    if scatters:
        caption.append("Scatter plots compare gain with selected inputs to the leave-one-dataset-out rules. "
                       "Text length is the median number of characters. Redundancy measures how well non-text "
                       "columns predict decision outputs. Each point represents one dataset, coloured by task.")
    yield fig, name, " ".join(caption)


def labelled_data(curves, *, name, what, representations=None):
    """B5 summary: pooled headroom share gained against labelled training rows (log2), main and
    extended curves, mean over the common predictor panel."""
    if curves is None or curves.empty:
        return
    from study.notebook_views.group_b import (
        SIZE_ARMS,
        SIZE_POOLING,
        _size_legend,
        _size_lines,
    )

    representations = representations or SIZE_ARMS
    data = curves[curves.representation.isin(representations) & curves.model_id.eq("all")]
    present = [c for c in ("main", "extended") if c in set(data.curve)]
    if data.empty or not present:
        return
    fig, axes = plt.subplots(1, len(present), figsize=(style.WIDTH_FULL, 2.9), layout="constrained",
                             squeeze=False, sharey=True)
    arms = [r for r in representations if r in set(data.representation)]
    for k, (ax, curve) in enumerate(zip(axes[0], present)):
        part = data[data.curve.eq(curve)]
        _size_lines(ax, part, arms, "all")
        aggregate = part[part.model_id.eq("all")]
        missing = aggregate.groupby("training_size").pooled.count()
        for size in missing.index[missing.eq(0)]:
            x = np.log2(size)
            ax.axvspan(x - .21, x + .21, color=style.FAINT_COLOR, zorder=-2)
            ax.text(x, .5, "Ratio unavailable", rotation=90, ha="center", va="center",
                    transform=ax.get_xaxis_transform(), fontsize=7.2, color=style.MEDIAN_COLOR)
        ax.yaxis.set_major_formatter("{x:.0%}")
        ax.set_xlabel("Labelled training rows", fontsize=7.5)
        n = int(part.datasets.max())
        ax.set_title(f"{LETTERS[k]}  {'Main curve' if curve == 'main' else 'Extended curve'} ({n} datasets)",
                     loc="left", fontsize=8)
    axes[0, 0].set_ylabel("Share of the gap closed", fontsize=7.5)
    _size_legend(fig, arms)
    yield fig, name, (
        f"{what} (B5). Share of the gap to a perfect score closed by adding text to the same "
        "predictor on the same training rows. Each step doubles the sample. A k denotes 1,024 rows. "
        f"{SIZE_POOLING} Vertical lines show 95% intervals. Points at each budget are offset for "
        "readability. The main curve covers every dataset through 2,048 rows. The extended curve covers only "
        "the datasets with at least 16,384 training rows in every fold, at every size. The decision line "
        "uses both views and the median over the complete decision-model cohort. Frozen embeddings "
        "and the supervised probe use E5-small per column. Both panels share one axis. A missing "
        "point means the gap ratio is unavailable for the full cohort. Raw gains remain in B5.")


def quality_vs_compute(points, *, name, what, fit_arms=None, show_extraction=True):
    """Use distinct units and independent row orders for two different resource questions."""
    if points is None or points.empty:
        return
    extraction, training = "gpu_hours_per_1000_requests", "fit_hours_per_1000_rows"
    models = points.loc[points.representation.str.startswith("decision/both/") &
                        ~points.representation.str.endswith("/median")].copy()
    panels = []
    aligned = "utility" in models.columns
    if show_extraction and extraction in models:
        if aligned:
            models = models[np.isfinite(models.utility)].assign(value=lambda t: t.utility)
        if (models[extraction] > 0).any():
            panels.append((models, extraction, "GPU-seconds per 1,000 requests"))
    if training in points:
        individual = points.representation.str.match(r"^decision(?:\+\w+)?/") & ~points.representation.str.endswith("/median")
        compares = points.loc[~individual]
        if fit_arms is not None:
            compares = compares[compares.representation.isin(fit_arms)]
        if (compares[training] > 0).any():
            panels.append((compares, training, "Fit seconds per 1,000 rows"))
    for frame, cost, unit in panels:
        if frame.empty:
            continue
        training_cost = cost == training
        height = min(style.MAX_HEIGHT, max(2.1, len(frame) * .217 + .81))
        fig, (quality, timing) = plt.subplots(1, 2, figsize=(style.WIDTH_FULL, height), layout="constrained")
        table = frame.sort_values(["value", "representation"], ascending=[False, True])
        names = []
        for i, row in enumerate(table.itertuples()):
            arm = row.representation
            key = arm.rsplit("/", 1)[-1]
            names.append(arm_label(arm) if training_cost else style.DECISION_SHORT.get(key, key))
            color = style.MODE_COLORS["both"] if arm.startswith("decision") else style.PREDICTOR_INK
            quality.barh(i, row.value, height=.42, color=color, zorder=2)
            _side_value(quality, i, row.value, fmt=".1%", color=color)
            amount = getattr(row, cost) * 3600.
            if np.isfinite(amount) and amount > 0:
                if training_cost:
                    timing.scatter(amount, i, s=22, color=style.MODE_COLORS["per_column"], zorder=3,
                                   linewidths=.5, edgecolors="white")
                else:
                    timing.barh(i, amount, height=.42, color=style.MODE_COLORS["per_column"], zorder=2)
                _side_value(timing, i, amount, fmt=".3g" if training_cost else ".1f")
            else:
                timing.text(.5, i, "unmeasured", transform=timing.get_yaxis_transform(),
                            ha="center", va="center", fontsize=7)
        for ax in (quality, timing):
            ax.set_ylim(len(table) - .5, -.5)
            shade_rows(ax, len(table))
            layout.light_grid(ax)
            ax.tick_params(labelsize=7.1, length=0)
            ax.spines["left"].set_visible(False)
            ax.margins(x=.08)
        quality.set_yticks(range(len(names)), labels=names, fontsize=7.4)
        timing.set_yticks([])
        if training_cost:
            timing.set_xscale("log")
        quality.xaxis.set_major_formatter("{x:.0%}")
        title = "Median gap closed" if training_cost or not aligned else "B1 score"
        quality.set_title(title, fontsize=8.5, loc="left")
        timing.set_title(unit, fontsize=8.5, loc="left")
        quality.set_xlabel("More of the gap closed →", fontsize=7.5)
        timing.set_xlabel("← Less fit time   ·   log scale" if training_cost else "← Less extraction time", fontsize=7.5)
        if training_cost:
            description = (
                "The left panel shows the median across predictors of their mean gain as a share of the "
                "gap to a perfect score. Green indicates decision features. The right panel shows median "
                "time to fit the predictor per 1,000 training rows. Whole systems include their native "
                "text processing in the measured fit and use the median structured baseline as a reference.")
        else:
            if aligned:
                n = table.eligible_datasets.dropna().unique()
                scope = f"the same {int(n[0])} eligible datasets" if len(n) == 1 else "eligible datasets"
                measure = f"The B1 score averages the share of the gap closed across predictors and {scope}. "
            else:
                measure = "The left panel shows the median of the predictor-specific mean shares of the gap closed. "
            description = (
                measure + "Right bars show GPU-seconds spent extracting joint and separate answers per "
                "1,000 distinct requests. A row can generate several requests. Reusing the stored answers "
                "requires no additional extraction.")
        yield fig, name if not training_cost else name + "_fits", f"{what}. {description}"
