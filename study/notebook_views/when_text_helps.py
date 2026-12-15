"""B6 figures: when and for whom do decision features help?

Reads the B6 study export through `group_b_views`. Every
function yields ``(figure, name, caption)`` and yields nothing for an empty table. Descriptive
and observational: associations, not causal effects; no decision model is selected.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from decisionlift.reporting import layout, style
from study.notebook_views.group_b import (
    LETTERS,
    MARKERS,
    PREDICTORS,
    TASK_UNITS,
    _dataset_rows,
    _family_layout,
    _family_title,
    _zero,
    predictor_handles,
)

PROPERTY_LABELS = {
    "n_rows": "rows", "log10_n_rows": "log10 rows", "n_text_fields": "text columns",
    "n_non_text_fields": "non-text columns", "n_classes": "classes",
    "median_text_chars": "median text length", "log10_median_text_chars": "log10 median text length",
    "missing_text_share": "empty-text share", "repeated_text_share": "repeated-text share",
    "unseen_text_share": "unique row-text share", "free_text_share": "free-text column share",
    "decision_redundancy_r2": "decision redundancy (all rows)",
    "pilot_redundancy_r2": "decision redundancy (200 rows/model)",
    "baseline_headroom": "baseline headroom",
    "a1_consensus_agreement": "A1 cross-model agreement",
    "a1_mean_top_probability": "A1 mean top probability",
}
DIAGNOSTIC_LABELS = {"standalone_classification_auc": "Classification\nAUC",
                     "standalone_regression_spearman": "Regression\nSpearman ρ",
                     "calibration_ece": "Calibration error\n(ECE)",
                     "consensus_distance": "Distance to\nconsensus",
                     "stability_excess_tv": "Excess change\nover replay"}
INPUT_SETS = {"pre_extraction": "Text length",
              "pilot": "Length + pilot redundancy",
              "label_free": "Length + agreement",
              "post_extraction": "Length + full redundancy"}
WITHIN = {"mean_top_probability": "Top probability", "consensus_distance": "Distance to consensus",
          "stability_excess_tv": "Change beyond replay", "meaning_following": "Meaning reversal ratio"}


def within_dataset_relations(table):
    """Within each dataset, compare decision models. Then average those correlations."""
    if table is None or table.empty or not table.status.eq("estimated").any():
        return
    if not table.outcome.eq("headroom_share").all() or table.duplicated(["model_id", "diagnostic"]).any():
        raise ValueError("Expected one headroom association per predictor and diagnostic")
    if set(table.diagnostic) - WITHIN.keys() or set(table.model_id) - set(PREDICTORS):
        raise ValueError("Register new B6 diagnostics and predictors before plotting")
    models = [m for m in PREDICTORS if m in set(table.model_id)]
    fig, axes = plt.subplots(2, 2, layout="constrained", figsize=style.B6_WITHIN_SIZE)
    for k, (diagnostic, title) in enumerate(WITHIN.items()):
        ax = axes.flat[k]
        part = table.loc[table.diagnostic.eq(diagnostic)].set_index("model_id")
        ax.set_title(f"{LETTERS[k]}   {title}", loc="left", fontsize=8, fontweight="semibold")
        ax.set_yticks(range(len(models)), [style.PREDICTOR_LABELS[m] for m in models], fontsize=7)
        ax.set_ylim(len(models) - .5, -.5)
        ax.set_xticks([-1, -.5, 0, .5, 1])
        ax.set_xlim(-1.04, 1.04)
        ax.tick_params(labelsize=7, length=0)
        _zero(ax)
        layout.light_grid(ax)
        for i, m in enumerate(models):
            if i % 2 == 0:
                ax.axhspan(i - .5, i + .5, color=style.ROW_BAND, linewidth=0, zorder=-2)
            if m not in part.index or part.loc[m, "status"] != "estimated":
                ax.text(.5, i, "unavailable", ha="center", va="center", fontsize=7,
                        transform=ax.get_yaxis_transform(), color=style.PREDICTOR_INK,
                        bbox=dict(boxstyle="square,pad=0.15", fc=style.ROW_BAND if i % 2 == 0 else "white", ec="none"))
                continue
            row = part.loc[m]
            ax.hlines(i, row.within_ci_low, row.within_ci_high, color=style.PREDICTOR_INK, lw=1.15)
            ax.scatter(row.mean_within_rho, i, marker=MARKERS[m], facecolor="white", s=18,
                       edgecolor=style.PREDICTOR_INK, linewidth=.9, zorder=3)
            ax.text(1.03, i, f"{row.mean_within_rho:+.2f} ({int(row.datasets)})",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=7)
    fig.supxlabel("Mean within-dataset Spearman correlation with the share of headroom gained", fontsize=8)
    yield fig, "b6_within_dataset", (
        "Each dataset ranks decision models by a behaviour and by the gain from their combined views. "
        "Points average these Spearman correlations equally across eligible datasets (counts in parentheses). "
        "Lines show 95% dataset bootstrap intervals. The reversal ratio compares distances before and "
        "after realignment. It is undefined when the answer never moves. These associations are descriptive."
    )


def headroom_and_associations(headroom, associations, *, name, what,
                              representation="decision/both/median"):
    """(a) Median-model gain against the baseline headroom per dataset, per task family;
    (b) Spearman rho of each moderator with that gain, per predictor (BH asterisks)."""
    if headroom is None or headroom.empty:
        return
    assoc = (associations[associations.representation.eq(representation) & associations.task_family.eq("all")
                          & associations.outcome.eq("headroom_share")]
             if associations is not None and not associations.empty and {"outcome", "task_family"} <= set(associations)
             else None)
    has_b = assoc is not None and not assoc.empty and assoc.spearman_rho.notna().any()
    fig = plt.figure(figsize=(style.WIDTH_FULL, style.MAX_HEIGHT if has_b else 2.5), layout="constrained")
    grid = fig.add_gridspec(2 if has_b else 1, 2, height_ratios=[1, 1.25] if has_b else [1])
    for j, family in enumerate(style.TASK_FAMILIES):
        ax = fig.add_subplot(grid[0, j])
        part = headroom[headroom.task_family.eq(family)]
        if part.empty:
            ax.axis("off")
            continue
        colors = [style.TASK_COLORS[t] for t in part.task_type]
        ax.vlines(part.headroom, part.low, part.high, colors=colors, lw=0.5, alpha=0.6)
        ax.scatter(part.headroom, part.value, s=14, c=colors, linewidths=0, zorder=3)
        top = float(np.nanmax([part.headroom.max(), part.high.max(), 0.01])) * 1.08
        ax.plot([0, top], [0, top], color=style.MEDIAN_COLOR, lw=0.6, ls="--")
        ax.set_xlim(0, top)
        _zero(ax, "y")
        layout.light_grid(ax, axis="both")
        ax.tick_params(labelsize=6.5)
        ax.set_xlabel("Baseline headroom, 1 − no-text score", fontsize=7)
        ax.set_ylabel(f"Gain ({TASK_UNITS[family]}; ↑ better)", fontsize=7)
        ax.text(0.97 * top, 0.97 * top, "closes all headroom", rotation=0, ha="right", va="top", fontsize=6.5,
                color=style.MEDIAN_COLOR)
        _family_title(ax, family, len(part), letter=LETTERS[j])
    if has_b:
        ax = fig.add_subplot(grid[1, :])
        table = assoc.pivot_table(index="property", columns="model_id", values="spearman_rho")
        qs = assoc.pivot_table(index="property", columns="model_id", values="q_value_bh")
        properties = [p for p in PROPERTY_LABELS if p in table.index] + sorted(set(table.index) - set(PROPERTY_LABELS))
        models = [m for m in PREDICTORS if m in table.columns]
        table, qs = table.reindex(index=properties, columns=models), qs.reindex(index=properties, columns=models)
        image = ax.imshow(table.to_numpy(float).T, cmap=style.EFFECT_CMAP, vmin=-1, vmax=1, aspect="auto")
        for (i, j), value in np.ndenumerate(qs.to_numpy(float).T):
            if np.isfinite(value) and value <= 0.10:
                ax.text(j, i, "*", ha="center", va="center", fontsize=9)
        ax.set_yticks(range(len(models)), [style.PREDICTOR_LABELS.get(m, m) for m in models], fontsize=6.5)
        ax.set_xticks(range(len(properties)), [PROPERTY_LABELS.get(p, p.replace("_", " ")) for p in properties],
                      rotation=35, ha="right", fontsize=6.5)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title("c  Which dataset properties track the headroom share gained?", loc="left",
                     fontsize=8)
        bar = fig.colorbar(image, ax=ax, shrink=0.8, pad=0.01)
        bar.set_label("Spearman ρ over datasets", fontsize=7)
        bar.ax.tick_params(labelsize=6.5)
    fig.legend(handles=layout.task_handles(marker=True), loc="outside lower center", ncol=3,
               frameon=False, fontsize=7)
    yield fig, name, (
        f"{what}. (a, b) Per dataset, the gain of the median decision model's both-view features over "
        "the no-text baseline against the baseline headroom (one minus the no-text score), each the "
        "median over the four predictors (line: predictors' range of the gain); the dashed diagonal "
        "is the ceiling where the gain closes all headroom. Classification and regression on separate "
        "axes."
        + (" (c) Each property's Spearman correlation with the share of headroom gained "
           "across datasets for each predictor. Asterisks mark Benjamini–Hochberg q ≤ 0.10 after "
           "separate adjustment for primary and exploratory tests (5,000 permutations). Baseline "
           "headroom uses test labels and also divides the gain, so this association is descriptive."
           if has_b else ""))


def diagnostics_vs_usefulness(table, relations, *, name, what):
    """Per decision model: four Group A diagnostics against equal-dataset usefulness."""
    if table is None or table.empty:
        return
    columns = [c for c in DIAGNOSTIC_LABELS if c in table and table[c].notna().any()]
    if not columns:
        return
    fig, axes = plt.subplots(1, len(columns), figsize=(style.WIDTH_FULL, 2.75), layout="constrained",
                             sharey=True, squeeze=False)
    stats = relations.set_index("property") if relations is not None and not relations.empty else None
    colors = [style.decision_color(p) for p in table.provider] if "provider" in table else style.MEDIAN_COLOR
    for k, (ax, column) in enumerate(zip(axes[0], columns)):
        ax.vlines(table[column], table.low, table.high, colors=colors, lw=0.7, alpha=0.5)
        ax.scatter(table[column], table.usefulness, s=16, c=colors, zorder=3, linewidths=0.3, edgecolors="white")
        _zero(ax, "y")
        layout.light_grid(ax, axis="both")
        ax.tick_params(labelsize=6.5)
        ax.set_xlabel(DIAGNOSTIC_LABELS[column], fontsize=7)
        if stats is not None and column in stats.index:
            row = stats.loc[column]
            ax.set_title(f"{LETTERS[k]}  ρ = {row.spearman_rho:.2f}, q = {row.q_value_bh:.2f}", loc="left",
                         fontsize=7)
    axes[0, 0].set_ylabel("Mean headroom share\n(all datasets; ↑ more useful)", fontsize=7)
    if "provider" in table:
        fig.legend(handles=style.family_handles(list(table.provider), marker="o", size=4),
                   loc="outside lower center", ncol=3, frameon=False, fontsize=7)
    yield fig, name, (
        f"{what}: each point is one decision model ({len(table)} models; colour = architecture family): "
        "its Group A diagnostic "
        "(joint requests, distinct inputs, equal dataset weight) against the equal-dataset mean share "
        "of the baseline headroom gained by its both-view features over all datasets, averaged over "
        "the four predictors (line: predictors' range). Titles give Spearman ρ across models with a "
        "Benjamini-Hochberg q over the diagnostics shown (permutation p-values). Exploratory: size, "
        "training data and readout are confounded across models.")


def column_refits(table, *, name, what):
    """Per dataset: one dot per text column, the median drop when that column's block is removed."""
    if table is None or table.empty:
        return
    fig, axes, families, rows, names = _family_layout(table, row_height=0.26, extra=1.3)
    types = [t for t in style.FIELD_TYPE_COLORS if "field_type" in table and t in set(table.field_type)]
    for ax, family in zip(axes, families):
        order = [d for d, _ in rows[family]]
        y = {d: i for i, d in enumerate(order)}
        part = table[table.dataset_id.isin(order)]
        colors = ([style.FIELD_TYPE_COLORS.get(t, style.MEDIAN_COLOR) for t in part.field_type]
                  if "field_type" in part else style.MEDIAN_COLOR)
        jitter = np.random.default_rng(2).uniform(-0.15, 0.15, len(part))
        ax.scatter(part.value, part.dataset_id.map(y) + jitter, s=14, c=colors, linewidths=0, zorder=3)
        _zero(ax)
        _dataset_rows(ax, rows[family], names)
        layout.light_grid(ax)
        _family_title(ax, family, len(order), letter=LETTERS[families.index(family)])
        ax.set_xlabel(f"Score lost when the column's block is removed\n({TASK_UNITS[family]}; → column helps)",
                      fontsize=7)
        ax.tick_params(axis="x", labelsize=6.5)
    if types:
        fig.legend(handles=[Line2D([], [], ls="none", marker="o", ms=4, color=style.FIELD_TYPE_COLORS[t],
                                   label=t.replace("_", " ")) for t in types],
                   loc="outside lower center", ncol=len(types), frameon=False, fontsize=7)
    yield fig, name, (
        f"{what}: per dataset with at least two text columns ({table.dataset_id.nunique()} datasets, "
        f"{len(table)} columns), one dot per text column: the per-column decision arm's five-fold mean "
        "headline score minus that of the same arm refitted without the column's decision block "
        "(fold-paired; positive = the column's block helps), median over the selected decision models "
        "and then over the four predictors (small vertical jitter). Colour gives the label-free field "
        "type. No permutation importance, shuffling or SHAP.")


COHORT_ORDER = {"availability": ("present", "absent"),
                "decision_confidence": ("lt_0.5", "0.5_to_0.7", "0.7_to_0.9", "ge_0.9"),
                "decision_agreement": ("lt_0.5", "0.5_to_0.75", "0.75_to_1", "unanimous")}
COHORT_TITLES = {"availability": "Text present", "length": "Text length bin",
                 "baseline_entropy": "Baseline uncertainty", "decision_confidence": "Decision confidence",
                 "decision_agreement": "Model agreement"}


def cohort_benefits(table, *, name, what):
    """Equal-dataset mean row benefit per fixed label-free cohort, one row of panels per family."""
    if table is None or table.empty:
        return
    from study.group_b_views import COHORT_AXES

    families = [f for f in style.TASK_FAMILIES if f in set(table.task_family)]
    axes_names = [a for a in COHORT_AXES if a in set(table.axis)]
    fig, axes = plt.subplots(len(families), len(axes_names), squeeze=False, layout="constrained",
                             figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 0.9 + 1.75 * len(families))))
    for i, family in enumerate(families):
        for j, axis in enumerate(axes_names):
            ax = axes[i, j]
            part = table[table.task_family.eq(family) & table.axis.eq(axis)]
            cohorts = list(dict.fromkeys(part.sort_values("cohort").cohort))
            fixed = COHORT_ORDER.get(axis)
            if fixed:
                cohorts = [c for c in fixed if c in cohorts] + [c for c in cohorts if c not in fixed]
            cohorts = [c for c in cohorts if c != "missing"] + (["missing"] if "missing" in cohorts else [])
            for mode in ("per_column", "joint", "both"):
                rows = part[part["mode"].eq(mode)].set_index("cohort").reindex(cohorts)
                x = np.arange(len(cohorts))
                ax.fill_between(x, rows.low, rows.high, color=style.MODE_COLORS[mode], alpha=0.12, lw=0)
                ax.plot(x, rows.mean_benefit, color=style.MODE_COLORS[mode], lw=1, marker="o", ms=2.5)
            _zero(ax, "y")
            ax.set_xticks(range(len(cohorts)), [c.replace("_to_", "–").replace("_", " ") for c in cohorts],
                          rotation=45, ha="right", fontsize=6)
            ax.tick_params(axis="y", labelsize=6)
            layout.light_grid(ax, axis="y")
            if i == 0:
                ax.set_title(f"{LETTERS[j]}  {COHORT_TITLES.get(axis, axis)}", loc="left", fontsize=7)
            if j == 0:
                ax.set_ylabel(("Classification\nlog-loss benefit" if family == "classification"
                               else "Regression\nscaled-SE benefit") + " (↑)", fontsize=7)
    fig.legend(handles=[Line2D([], [], color=style.MODE_COLORS[m], lw=1, marker="o", ms=2.5,
                               label=f"Decision, {m.replace('_', ' ')}") for m in ("per_column", "joint", "both")],
               loc="outside lower center", ncol=3, frameon=False, fontsize=7)
    yield fig, name, (
        f"{what}: equal-dataset mean held-out row benefit (no-text loss minus the decision arm's loss; "
        "log loss for classification, squared error over the training-target variance for regression; "
        "positive = the arm helped) within fixed label-free cohorts, averaged over the four predictors "
        "(band: their range) per decision view. Rows: classification and regression; columns: text "
        "availability, training-defined text-length bins, baseline uncertainty quartile bins, decision "
        "confidence and cross-model agreement. Observational, not causal.")


def lodo(predictions, summary, *, name, what):
    """(a) LODO predicted against actual gain per input set; (b) regret against always/never."""
    if predictions is None or predictions.empty:
        return
    for table in (predictions, summary):
        if table is not None and not table.empty and (
                "outcome" not in table or not table.outcome.eq("headroom_share").fillna(False).all()):
            raise ValueError("B6 LODO figures require headroom-share predictions and regret")
    sets = [s for s in INPUT_SETS if s in set(predictions.input_set)]
    if set(predictions.input_set) != set(sets) or set(predictions.model_id) - set(PREDICTORS):
        raise ValueError("Register new B6 rule inputs and predictors before plotting")
    short = {"pre_extraction": "Length only", "pilot": "+ Pilot",
             "label_free": "+ Agreement", "post_extraction": "+ All rows"}
    has_regret = summary is not None and "regret" in summary and summary.regret.notna().any()
    width, height = style.B6_RULE_SIZE
    fig = plt.figure(figsize=(width, height if has_regret else height * .6), layout="constrained")
    grid = fig.add_gridspec(2 if has_regret else 1, len(sets), height_ratios=[1, 1.05] if has_regret else [1])
    shared = None
    for j, input_set in enumerate(sets):
        ax = fig.add_subplot(grid[0, j], sharex=shared, sharey=shared)
        shared = shared or ax
        part = predictions[predictions.input_set.eq(input_set)]
        for model in [m for m in PREDICTORS if m in set(part.model_id)]:
            rows = part[part.model_id.eq(model)]
            ax.scatter(rows.predicted, rows.actual, s=9, marker=MARKERS[model], facecolors="none",
                       edgecolors=style.PREDICTOR_INK, linewidths=0.5, alpha=0.7)
        _zero(ax, "x")
        _zero(ax, "y")
        ax.tick_params(labelsize=6.5)
        ax.set_title(f"{LETTERS[j]}  {short[input_set]}", loc="left", fontsize=7.4)
        ax.set_xlabel("Predicted gain", fontsize=7)
        ax.locator_params(axis="x", nbins=3)
        if j == 0:
            ax.set_ylabel("Observed gain", fontsize=7)
        else:
            ax.tick_params(labelleft=False)
        layout.light_grid(ax, axis="both")
    if has_regret:
        ax = fig.add_subplot(grid[1, :])
        labels = [INPUT_SETS[s] for s in sets] + ["Always use", "Never use"]
        models = [m for m in PREDICTORS if m in set(summary.model_id)]
        for k, model in enumerate(models):
            rows = summary[summary.model_id.eq(model) & summary.input_set.isin(sets)].set_index("input_set")
            rows = rows[rows.regret.notna()]
            if rows.empty:
                continue
            values = [rows.regret.get(s, np.nan) for s in sets]
            for baseline in ("regret_always", "regret_never"):
                valid = rows[baseline].dropna().to_numpy(float)
                if len(valid) and not np.allclose(valid, valid[0]):
                    raise ValueError(f"LODO rules for {model} disagree on {baseline} for the shared cohort")
                values.append(valid[0] if len(valid) else np.nan)
            offset = (k - (len(models) - 1) / 2) * 0.19
            ax.scatter(values, np.arange(len(labels)) + offset, marker=MARKERS[model], s=12, facecolors="none",
                       edgecolors=style.PREDICTOR_INK, linewidths=0.6)
        for i, s in enumerate(sets):
            p = summary[summary.input_set.eq(s)].get("shuffle_p_rho")
            if p is not None and p.notna().any():
                ax.annotate(f"p = {p.min():.3f}–{p.max():.3f}", (1.04, i),
                            xycoords=("axes fraction", "data"), fontsize=7, ha="left", va="center",
                            color=style.MEDIAN_COLOR)
        ax.set_yticks(range(len(labels)), labels, fontsize=6.5)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.set_xlabel("Mean regret across datasets (oracle gain minus realised gain, lower is better)", fontsize=7)
        ax.set_title(f"{LETTERS[len(sets)]}  Regret of each rule against always and never using the features",
                     loc="left", fontsize=7.5)
        layout.light_grid(ax)
    fig.legend(handles=predictor_handles([m for m in PREDICTORS if m in set(predictions.model_id)]),
               loc="outside lower center", ncol=7, frameon=False, fontsize=6.5)
    yield fig, name, (
        f"{what}. Each point in the top row compares a prediction for a held-out dataset with the observed "
        "median gain across decision models using both views. Ridge regression (alpha 1) uses properties "
        "standardised on the other datasets. Each rule uses text length alone or adds one measure. "
        "Redundancy uses 200 rows per model in the pilot or all rows after extraction. Agreement requires "
        "existing responses. The upper right and lower left quadrants give the correct decision about using text. "
        + ("The bottom panel compares using features when predicted gain is positive with always or never using them. "
           "Both gain and regret are fractions of the remaining headroom. Ranges give the rank correlation "
           "p-values across predictors from 2,000 shuffles that refit the rule."
           if has_regret else "Gains are fractions of the remaining headroom. Regret estimates are unavailable."))
