"""B2/B3 views of the contribution of answers alongside text embeddings.

Each function yields ``(figure, name, caption)`` and nothing for an empty table.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from decisionlift.evaluations.common.gains import TIE_TOLERANCE
from decisionlift.reporting import layout, style
from study.notebook_views.group_b import (
    ENCODER_NAMES,
    MARKERS,
    PREDICTORS,
    TASK_UNITS,
    ordered_datasets,
    predictor_handles,
    reading,
)

SCOPES = {"per_column": "Per column, PCA32", "joint": "Joint, PCA64"}
RAW_WIDTHS = {"e5_small_v2": 384, "e5_large_v2": 1024, "qwen3_embedding_0_6b": 1024}


def _increment_design(phase):
    if phase == "B4":
        from decisionlift.api import load_yaml

        return tuple(load_yaml("B4")["candidate_models"]), "native text", "native", (
            "Each system retains its original structured and text inputs.")
    embedding = {"B2": "frozen E5", "B3": "fine-tuned E5"}[phase]
    return PREDICTORS, embedding, "e5", (
        f"Each predictor retains its structured inputs and {embedding}-small, compressed to 32 components per field.")


def answer_increments(table, phase):
    """Keep adverse predictor-specific changes visible beside the equal-predictor means."""
    if table is None or table.empty:
        return
    predictors, reference, suffix, detail = _increment_design(phase)
    _, _, names = ordered_datasets(table.dataset_id)
    if set(table.model_id) - set(predictors):
        raise ValueError("Unknown tabular predictor in answer increments")
    groups = [(family, table[table.task_family.eq(family)]) for family in style.TASK_FAMILIES
              if family in set(table.task_family)]
    fig, axes = plt.subplots(len(groups), 2, layout="constrained", squeeze=False, sharey="row",
                             width_ratios=[3.6, 1], figsize=(style.WIDTH_FULL, style.MAX_HEIGHT))
    for (family, data), (ax, mean_ax) in zip(groups, axes):
        frame = data.pivot(index="dataset_id", columns="model_id", values="increment").reindex(columns=predictors)
        # A partial predictor grid can still report individual cells, never a partial average.
        means = frame.mean(axis=1, skipna=False).sort_values(ascending=False)
        frame = frame.loc[means.index]
        positions = np.arange(len(frame))
        for j, model in enumerate(predictors):
            for i, value in enumerate(frame[model]):
                if not np.isfinite(value):
                    ax.text(j, i, "—", ha="center", va="center", color=style.MEDIAN_COLOR)
                    continue
                category = "tie" if abs(value) <= TIE_TOLERANCE else ("win" if value > 0 else "loss")
                ink = style.WTL_COLORS[category]
                ax.barh(i, .98, left=j - .49, height=.95, color=ink,
                        alpha=.28 if category == "tie" else .15, lw=0)
                text = "≈0" if abs(value) < .00005 else f"{value:+.4f}"
                ax.text(j, i, text, ha="center", va="center", fontsize=7.1,
                        color=style.MEDIAN_COLOR if category == "tie" else ink)
        ax.set_xlim(-.5, len(predictors) - .5)
        ax.set_yticks(positions, [names.get(d, d) for d in frame.index])
        ax.set_xticks(range(len(predictors)), [style.PREDICTOR_LABELS.get(m, m) for m in predictors])
        ax.xaxis.tick_top()
        ax.set_ylim(len(frame) - .5, -.5)
        ax.set_title(f"{family.title()}    ·    {TASK_UNITS[family]} from adding answers to {reference}",
                     fontsize=8.5, pad=5, loc="left")
        for panel in (ax, mean_ax):
            panel.tick_params(length=0, labelsize=7.2, pad=3)
            panel.spines[:].set_visible(False)
        mean_ax.axvline(0, color=style.NON_TEXT_COLOR, lw=.7)
        mean_ax.barh(positions, means, height=.45, color=style.MEDIAN_COLOR)
        mean_ax.locator_params(axis="x", nbins=3)
        mean_ax.set_title("Mean", loc="left", fontsize=8.2)
        layout.light_grid(mean_ax)
    fig.legend(handles=[Patch(color=style.WTL_COLORS[k], label=label) for k, label in [
        ("win", "Improvement"), ("tie", f"Within ±{TIE_TOLERANCE:g}"), ("loss", "Loss")]],
        ncol=3, loc="outside lower center", fontsize=7.3)
    yield fig, f"{phase.lower()}_added_to_{suffix}", (
        f"Change in held-out score from adding answers. {detail} "
        "Each cell subtracts the score without answers from the median score "
        "over the decision models using both separate and joint answers. Bars average across all "
        "predictors on the same dataset. Classification uses ROC AUC or macro one-vs-rest AUC. "
        "Regression uses R². Colour reflects the unrounded difference.")


def describe_increments(table, phase):
    """Report the raw effect and its consistency without counting predictors as independent tasks."""
    if table.empty:
        return
    predictors, *_ = _increment_design(phase)
    notes = []
    for family in style.TASK_FAMILIES:
        group = table[table.task_family.eq(family)]
        if group.empty:
            continue
        x = group.pivot(index="dataset_id", columns="model_id", values="increment").reindex(columns=predictors)
        x = x.dropna()
        if x.empty:
            continue
        improved = int((x > TIE_TOLERANCE).sum().sum())
        worse = int((x < -TIE_TOLERANCE).sum().sum())
        notes.append(f"**{family.title()}** averaged **{x.mean(axis=1).mean():+.4f} {TASK_UNITS[family]}** "
                     f"across {len(x)} datasets. Of {x.size} paired comparisons, {improved} improved, "
                     f"{x.size - improved - worse} were within ±{TIE_TOLERANCE:g} and {worse} declined.")
    if notes:
        reading(" ".join(notes))


def pca_variance(table, *, name="pca_training_variance"):
    """Training explained-variance fraction of the outer-training PCA fits per encoder and scope."""
    if table is None or table.empty:
        return
    data = table.dropna(subset=["training_explained_variance_fraction"])
    encoders = [e for e in style.EMBEDDING_COLORS if e in set(data.encoder)]
    scopes = [s for s in SCOPES if s in set(data.pca_scope)]
    fig, axes = plt.subplots(1, len(scopes), figsize=(style.WIDTH_FULL, 2.9), layout="constrained",
                             sharey=True, squeeze=False, gridspec_kw={"width_ratios": [1.35, 1][:len(scopes)]})
    rng = np.random.default_rng(0)
    for k, (ax, scope) in enumerate(zip(axes[0], scopes)):
        part = data[data.pca_scope.eq(scope)]
        means = part.groupby(["encoder", "dataset_id", "task_type", "text_group"],
                             as_index=False).training_explained_variance_fraction.mean()
        for i, encoder in enumerate(encoders):
            rows = means[means.encoder.eq(encoder)]
            values = rows.training_explained_variance_fraction
            if values.empty:
                continue
            q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            color = style.EMBEDDING_COLORS[encoder]
            ax.add_patch(plt.Rectangle((i - 0.32, q1), 0.64, q3 - q1, facecolor=color, alpha=0.12, lw=0,
                                       zorder=1))
            x = i + rng.uniform(-0.24, 0.24, len(rows))
            ax.scatter(x, values, s=9, linewidths=0, alpha=0.8, c=[style.TASK_COLORS[t] for t in rows.task_type],
                       zorder=2)
            ax.hlines(median, i - 0.34, i + 0.34, color=color, lw=2.2, zorder=3)
            ax.annotate(f"{median:.2f}", (i + 0.36, median), fontsize=6.5, va="center", color=color,
                        fontweight="semibold")
        components = 32 if scope == "per_column" else 64
        ax.set_xticks(range(len(encoders)),
                      [f"{ENCODER_NAMES.get(e, e)}\n{RAW_WIDTHS.get(e, '?')} → {components}" for e in encoders],
                      fontsize=7)
        for tick, encoder in zip(ax.get_xticklabels(), encoders):
            tick.set_color(style.EMBEDDING_COLORS[encoder])
        ax.set_xlim(-0.55, len(encoders) - 0.35)
        ax.set_ylim(0, 1.02)
        ax.tick_params(axis="y", labelsize=6.5)
        ax.tick_params(axis="x", length=0)
        layout.light_grid(ax, axis="y")
        unit = "dataset × text column" if scope == "per_column" else "dataset"
        n = len(means[means.encoder.eq(encoders[0])]) if encoders else 0
        ax.set_title(f"{'ab'[k]}  {SCOPES[scope]} ({n} fits, one dot per {unit})", loc="left", fontsize=7.5)
    axes[0, 0].set_ylabel("Training variance kept by the PCA\n(explained-variance fraction)", fontsize=7)
    handles = layout.task_handles(marker=True) + [
        Line2D([], [], color=style.MEDIAN_COLOR, lw=2.2, label="Median (value printed)"),
        plt.Rectangle((0, 0), 1, 1, facecolor=style.MEDIAN_COLOR, alpha=0.12, label="Interquartile range")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False, fontsize=7)
    n = data.dataset_id.nunique()
    yield fig, name, (
        "Cumulative explained-variance fraction of the PCA fitted on outer-training rows only (mean over "
        f"the five outer folds) for each frozen encoder, {n} datasets: (a) per-column PCA32 per dataset "
        "and text column, (b) joint PCA64 per dataset; tick labels give the raw embedding width and the "
        "number of kept components. Marker colour gives the task; the bar and printed value are the "
        "median, the shaded box the interquartile range (encoder colour). Read from the prepared PCA "
        "stores (outer-training partitions only; inner binary partitions excluded). Variance retained is "
        "not predictive information.")


FAMILY_NAMES = {"embedding": "frozen", "tar": "TAR", "probe": "classifier"}


def complementarity(summary, *, name, what):
    """Row-benefit Spearman rho and top-10% overlap above chance, per decision view x family."""
    if summary is None or summary.empty:
        return
    data = summary[summary.aggregation.eq("mode_by_family")].copy()
    if data.empty:
        return
    data["row"] = (data.decision.str.split("/").str[1].str.replace("_", " ") + " vs "
                   + data.other.map(FAMILY_NAMES).fillna(data.other))
    data["excess"] = data.mean_jaccard_top - data.mean_jaccard_chance
    rows = sorted(set(data.row), key=lambda r: (r.split(" vs ")[1], ["per column", "joint", "both"].index(
        r.split(" vs ")[0]) if r.split(" vs ")[0] in ("per column", "joint", "both") else 9))
    models = [m for m in PREDICTORS if m in set(data.model_id)]
    offsets = dict(zip(models, np.linspace(-0.3, 0.3, max(len(models), 1))))
    fig, axes = plt.subplots(1, 2, figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.4 + 0.42 * len(rows))),
                             layout="constrained", sharey=True)
    mode_of = {r: r.split(" vs ")[0].replace(" ", "_") for r in rows}
    colors = [style.MODE_COLORS.get(mode_of[r], style.PREDICTOR_INK) for r in rows]
    for ax in axes:
        for i in range(0, len(rows), 2):
            ax.axhspan(i - 0.5, i + 0.5, color=style.FAINT_COLOR, lw=0, zorder=0)
    for model in models:
        frame = data[data.model_id.eq(model)].set_index("row").reindex(rows)
        y = np.arange(len(rows)) + offsets[model]
        axes[0].hlines(y, frame.rho_ci_low, frame.rho_ci_high, colors=colors, lw=0.7, alpha=0.6)
        axes[0].scatter(frame.mean_spearman_rho, y, marker=MARKERS[model], s=15, c=colors, linewidths=0,
                        zorder=3)
        axes[1].scatter(frame.excess, y, marker=MARKERS[model], s=15, c=colors, linewidths=0, zorder=3)
    for ax, label, title in zip(axes, ("Rank correlation of loss reductions\n(1 = identical ordering)",
                                       "Jaccard overlap above chance\n(0 = expected by chance)"),
                                ("a  Do the same rows benefit?", "b  Do the most-improved rows coincide?")):
        ax.axvline(0, color=style.MEDIAN_COLOR, lw=0.7)
        layout.light_grid(ax)
        ax.tick_params(labelsize=7)
        ax.set_xlabel(label, fontsize=7)
        ax.set_title(title, loc="left", fontsize=8)
    axes[0].set_yticks(range(len(rows)), [f"Decision {r}" for r in rows], fontsize=7)
    for tick, color in zip(axes[0].get_yticklabels(), colors):
        tick.set_color(color)
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    axes[0].tick_params(axis="y", length=0)
    fig.legend(handles=predictor_handles(models), loc="outside lower center", ncol=4, frameon=False, fontsize=7)
    n = (str(int(data.n_datasets.min())) if data.n_datasets.nunique() == 1
         else f"{int(data.n_datasets.min())}–{int(data.n_datasets.max())}")
    yield fig, name, (
        f"{what}. Each point compares the reductions in loss from two ways to use text on the same "
        "held-out rows of one predictor. The left panel shows Spearman correlations and 95% dataset "
        "bootstrap intervals. The right shows overlap among the most improved 10% of rows, measured "
        "by the Jaccard index minus its expectation for independent sets. We average over decision "
        f"models and text recipes within each dataset, then equally over {n} datasets. Marker shapes "
        "identify predictors. Overlap alone cannot tell us whether combining the inputs improves scores.")
