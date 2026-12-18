"""A1 figures distinguish outcome alignment, answer distributions and peer agreement."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

from decisionlift.reporting import layout, style
from study.notebook_views.decision_diagnostics import (
    _models,
    annotated_map,
    data_order,
    dataset_columns,
    distribution,
    distribution_key,
    model_ticks,
    row_guides,
)


def per_dataset(table, mode, metrics, weighting="unique_inputs"):
    """One value per dataset, model and mode: text fields averaged with equal weight."""
    if table.empty:
        return table
    frame = table[table.representation.eq(mode) & table.weighting.eq(weighting)]
    keys = ["dataset_id", "dataset", "task", "provider"]
    return frame.groupby(keys, sort=False)[metrics].mean().reset_index()


def _dataset_order(frame):
    rows = layout.ordered(frame.drop_duplicates("dataset")[["dataset", "task"]].sort_values("dataset"),
                          task="task")
    return rows.dataset.tolist(), rows.task.tolist()


def clustered_order(means: pd.DataFrame, names: list[str]) -> list[str]:
    """Average-linkage clustering of 1 - top-answer agreement (optimal leaf order)."""
    from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
    from scipy.spatial.distance import squareform

    if len(names) < 3:
        return names
    distance = pd.DataFrame(np.nan, index=names, columns=names)
    for row in means.itertuples():
        if row.model_a in distance.index and row.model_b in distance.index:
            distance.loc[row.model_a, row.model_b] = distance.loc[row.model_b, row.model_a] = 1 - row.top_agreement
    values = distance.to_numpy(float)
    np.fill_diagonal(values, 0)
    if not np.isfinite(values).all():
        fill = np.nanmax(values) if np.isfinite(values).any() else 1.0
        values = np.where(np.isfinite(values), values, fill)
    condensed = squareform(values, checks=False)
    tree = optimal_leaf_ordering(linkage(condensed, method="average"), condensed)
    return [names[i] for i in leaves_list(tree)]


ORDER_METRIC = "classification_auc"


def profile_order(values, roster=None):
    """Median ROC AUC over classification datasets, highest first."""
    return data_order(values, ORDER_METRIC, roster=roster or _models(values.provider))


def _spread_panels(values, names, definitions, title):
    """One range per model. The range describes differences between datasets."""
    panels = [p for p in definitions if values.loc[values.metric.eq(p[0]), "value"].notna().any()]
    if not panels or not names:
        return None
    fig, axes = plt.subplots(1, len(panels), sharey=True, squeeze=False,
                             figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.65 + 0.18 * len(names))))
    fig.suptitle(title, x=0.01, ha="left", fontweight="semibold")
    for ax, (metric, head, xlabel, limits, reference) in zip(axes[0], panels, strict=True):
        frame = values.loc[values.metric.eq(metric)].dropna(subset=["value"])
        row_guides(ax, len(names))
        for i, provider in enumerate(names):
            distribution(ax, i, frame.loc[frame.provider.eq(provider), "value"])
        lo, hi = limits
        lo, hi = min(lo, frame.value.min()), max(hi, frame.value.max())
        pad = (hi - lo) * 0.05
        ax.set_xlim(lo - pad, hi + pad)
        if reference is not None:
            ax.axvline(reference, color=style.WINDOW_COLOR, ls="--", lw=1, zorder=1)
        if metric == "overconfidence":
            ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}")
        elif metric == "binary_p_positive":
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(f"{head}\n{frame.dataset_id.nunique()} datasets", fontsize=8)
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.locator_params(axis="x", nbins=5)
    model_ticks(axes[0, 0], names)
    fig.legend(handles=distribution_key("datasets"), loc="outside lower center", ncol=3, fontsize=8)
    return fig


def model_profile_strip(values: pd.DataFrame, properties: pd.DataFrame | None = None, *, order=None):
    """Compare evidence from text with known labels, keeping the task scales separate."""
    if values.empty:
        return
    names = [p for p in (order or profile_order(values)) if p in set(values.provider)]
    panels = [
        ("classification_auc", "Class separation", "ROC AUC", (0.45, 1), 0.5),
        ("regression_spearman", "Outcome ordering", "Spearman ρ", (-0.1, 1), 0),
        ("overconfidence", "Confidence gap", "Confidence − accuracy (pp)", (-0.25, 0.25), 0),
    ]
    fig = _spread_panels(values, names, panels, "What can a decision model infer from text alone?")
    if fig is not None:
        yield fig, "model_profile_strip", (
            "Each row summarises one model’s answers with all text fields together. "
            "ROC AUC measures class separation, using macro one-vs-rest AUC for multiclass tasks. "
            "Spearman ρ compares expected evidence levels with regression outcomes. "
            "The confidence gap compares mean top probability with classification accuracy in percentage points. "
            "Dashed lines mark chance ordering, zero correlation and zero gap, respectively. "
            "Each dataset contributes once. Bars show the middle half when at least four values are available."
        )


def confidence_map(shape: pd.DataFrame, order=None):
    """Entropy by dataset, with a matched comparison to asking about each field separately."""
    joint = per_dataset(shape, "joint", ["mean_normalized_entropy"])
    if joint.empty:
        return
    datasets, tasks = _dataset_order(joint)
    names = [p for p in (order or _models(joint.provider)) if p in set(joint.provider)]
    matrix = joint.pivot(index="provider", columns="dataset", values="mean_normalized_entropy").reindex(
        index=names, columns=datasets)
    column = per_dataset(shape, "per_column", ["mean_normalized_entropy"])
    shift = (joint.set_index(["dataset_id", "provider"]).mean_normalized_entropy
             - column.set_index(["dataset_id", "provider"]).mean_normalized_entropy).dropna().rename("value")
    ratios = [3, 1] if not shift.empty else [1]
    fig, axes = plt.subplots(1, len(ratios), figsize=style.SYNTH_MAP_SIZE, sharey=True,
                             gridspec_kw={"width_ratios": ratios}, squeeze=False)
    ax = axes[0, 0]
    image = ax.imshow(matrix.to_numpy(float), cmap=style.A_ENTROPY_CMAP, norm=Normalize(0, 1),
                      interpolation="nearest", aspect="auto")
    dataset_columns(ax, datasets, tasks)
    model_ticks(ax, names)
    ax.set_title("How concentrated are answers to the full text?")
    bar = fig.colorbar(image, ax=ax, orientation="horizontal", location="top", shrink=0.87, aspect=32)
    bar.set_ticks([0, .5, 1], labels=["Certain · 0", "Entropy · 0.5", "Uniform · 1"], fontsize=8)
    bar.outline.set_visible(False)
    caption = ("Each cell shows mean normalised entropy across distinct texts in a dataset. "
               "Darker cells indicate more concentrated answers. An answer can be concentrated and wrong.")
    if not shift.empty:
        sx = axes[0, 1]
        row_guides(sx, len(names))
        shift = shift.reset_index()
        for i, provider in enumerate(names):
            distribution(sx, i, shift.loc[shift.provider.eq(provider), "value"])
        sx.axvline(0, color=style.MEDIAN_COLOR, lw=0.7)
        bound = max(0.1, np.ceil(np.max(np.abs(shift.value)) * 10) / 10)
        sx.set_xlim(-1.06 * bound, 1.06 * bound)
        sx.set_title("Change in entropy", fontsize=8.5)
        sx.set_xlabel("Joint − separate")
        sx.set_xticks([-bound, 0, bound])
        fig.legend(handles=distribution_key("datasets"), loc="outside lower center", ncol=3)
        caption += (" The right panel subtracts the mean entropy across separate field requests from the joint "
                    "entropy on each dataset. A negative change means the joint answer is more concentrated.")
    yield fig, "confidence_map", caption


def answer_preference_figure(preference: pd.DataFrame, order=None):
    """Describe the distribution of answers independently of labels."""
    if preference.empty:
        return
    names = [p for p in (order or _models(preference.provider)) if p in set(preference.provider)]
    panels = [
        ("binary_p_positive", "Positive class", "Median probability", (0, 1), 0.5),
        ("regression_level", "Evidence level", "Median expected level", (-2, 2), 0),
        ("regression_spread", "Uncertainty", "Mean spread in levels", (0, 2.5), None),
    ]
    fig = _spread_panels(preference, names, panels, "Which answers do models favour?")
    if fig is not None:
        yield fig, "answer_preference", (
            "The binary panel uses each dataset’s median probability for the positive class. "
            "For regression, an answer assigns probabilities to levels from −4 to +4. "
            "The middle panel uses the median expected level, the right panel the mean standard deviation "
            "within each distribution. Dashed lines mark equal binary probabilities and a neutral level. "
            "Each distinct joint request counts once within a dataset. The middle half is shown for four or more datasets."
        )


def agreement_figure(matrices: dict, order=None):
    """One clustered matrix: classification agreement below, regression agreement above the diagonal.

    ``matrices`` is `group_a.agreement_matrices`.
    """
    if not matrices:
        return
    names = sorted(set().union(*[set(m.index) for m, _ in matrices.values()]))
    mean = sum(m.reindex(index=names, columns=names) for m, _ in matrices.values()) / len(matrices)
    rows = [{"model_a": a, "model_b": b, "top_agreement": mean.loc[a, b]}
            for i, a in enumerate(names) for b in names[i + 1:] if np.isfinite(mean.loc[a, b])]
    names = clustered_order(pd.DataFrame(rows, columns=["model_a", "model_b", "top_agreement"]), _models(names))
    values = np.full((len(names), len(names)), np.nan)
    if "classification" in matrices:
        lower = matrices["classification"][0].reindex(index=names, columns=names).to_numpy(float)
        values[np.tril_indices(len(names), -1)] = lower[np.tril_indices(len(names), -1)]
    if "regression" in matrices:
        upper = matrices["regression"][0].reindex(index=names, columns=names).to_numpy(float)
        values[np.triu_indices(len(names), 1)] = upper[np.triu_indices(len(names), 1)]
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, style.MAX_HEIGHT))
    image = annotated_map(ax, values, cmap=style.AGREEMENT_CMAP, norm=Normalize(0, 1),
                          fmt=lambda v: f"{100 * v:.0f}")
    ax.set_aspect("equal")
    n = len(names)
    for k in range(n):
        ax.add_patch(Rectangle((k - .5, k - .5), 1, 1, color=style.FAINT_COLOR, linewidth=0))
    model_ticks(ax, names)
    model_ticks(ax, names, axis="x", rotation=45)
    counts = {family: d for family, (_, d) in matrices.items()}
    ax.set_title(f"Above diagonal   ·   Same regression level  ({counts.get('regression', 0)} datasets)", fontsize=8.5)
    bar = fig.colorbar(image, ax=ax, shrink=0.6, pad=0.025, format=PercentFormatter(1))
    bar.set_label("Same top answer (%)")
    bar.ax.tick_params(labelsize=8)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlabel(f"Below diagonal   ·   Same class  ({counts.get('classification', 0)} datasets)", fontsize=8.5)
    yield fig, "pairwise_agreement_joint", (
        "Cells show the percentage of distinct joint requests where two models choose the same class "
        "(lower triangle) or the same most likely evidence level (upper triangle). "
        "Ties abstain. Each dataset counts equally. Average-linkage clustering places models with "
        "similar answers together using the mean of the two agreements. Agreement can reflect shared errors."
    )
