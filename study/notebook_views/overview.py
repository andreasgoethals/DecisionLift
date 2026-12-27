"""Cross-study overview figures for `general/4_synthesis` (no letter-synthesis panels redrawn)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from decisionlift.reporting import layout, style

SHORT_ARMS = {
    "Decision, median model (both)": "Decision features",
    "Frozen E5-small, per-column PCA32": "Frozen E5",
    "Decision + E5, median model": "Frozen E5 + answers",
    "TAR E5-small, per-column PCA32": "Fine-tuned E5",
    "Decision + fine-tuned E5, median model": "Fine-tuned E5 + answers",
    "Label-trained classifier (E5-small)": "Probe on frozen E5",
}


def study_at_a_glance(table):
    """Keep AUC and R² apart. The pooled scales and medians remain in the report."""
    part = table[table.statistic.eq("mean") & table.scope.isin(["classification", "regression"])]
    if part.empty:
        return None
    arms = [key for key in SHORT_ARMS if key in set(part.arm)]
    arms.extend(key for key in part.arm.unique() if key not in SHORT_ARMS)
    scopes = [s for s in ("classification", "regression") if s in set(part.scope)]
    fig, axes = plt.subplots(1, len(scopes), figsize=(style.PAPER_SPAN, 1.99),
                             sharey=True, squeeze=False)
    for ax, task in zip(axes[0], scopes):
        rows = part[part.scope.eq(task)].set_index("arm").reindex(arms)
        ax.axvline(0, color=style.PAPER_RULE, lw=.8)
        for i, row in enumerate(rows.itertuples()):
            if not np.isfinite(row.estimate):
                continue
            if arms[i].startswith(("Frozen", "TAR")) and i + 1 < len(arms) and arms[i + 1].startswith("Decision +"):
                ax.axhspan(i - .48, i + 1.48, color=style.FAINT_COLOR, zorder=-2, lw=0)
            main = arms[i].startswith("Decision")
            ink = style.PAPER_ACCENT if main else style.PAPER_INK
            if np.isfinite(row.low) and np.isfinite(row.high):
                ax.hlines(i, row.low, row.high, color=ink, lw=1.05)
            ax.scatter(row.estimate, i, marker="D" if main else "o", color=ink, s=18, edgecolors="white", lw=.4, zorder=3)
            ax.text(.99, i, f"{row.estimate:+.3f}", va="center", ha="right", fontsize=7,
                    transform=ax.get_yaxis_transform(), color=ink)
        label, metric = ("Classification", "Change in AUC") if task == "classification" else ("Regression", "Change in R²")
        low, high = ax.get_xlim()
        ax.set_xlim(low, high + .4 * (high - low))
        ax.set_title(f"{label}   ·   {metric}", loc="left", fontsize=8, weight="bold", color=style.PAPER_INK)
        ax.locator_params(axis="x", nbins=4)
        ax.tick_params(axis="both", length=0, labelsize=7)
        layout.light_grid(ax)
    axes[0, 0].set_yticks(range(len(arms)), [SHORT_ARMS.get(k, k) for k in arms])
    axes[0, 0].set_ylim(len(arms) - .5, -.5)
    return fig, "study_at_a_glance", (
        "Change over the structured baseline, including indicators of text availability. Diamonds include "
        "joint and per-field decision probabilities. Circles use other text features alone. Shading pairs "
        "the same E5-small representation with and without answers. We take the median across decision "
        "models for each dataset and predictor, then average the changes over predictors and datasets. "
        "Lines show 95% dataset bootstrap intervals for individual points. ROC AUC (macro one-vs-rest for multiclass) and R² use separate scales."
    )


def confirmatory_forest(results):
    """Declared confirmatory contrasts: estimate with 95% CI, Holm-adjusted p and the
    Bayesian signed-rank posterior (left / ROPE / right) as a bar in the margin.

    ``results`` columns: contrast, estimate, low, high, p_holm, p_left, p_rope, p_right.
    """
    if results is None or results.empty:
        return None
    data = results.reset_index(drop=True)
    y = np.arange(len(data))
    fig, (ax, p_axis, bar) = plt.subplots(
        1, 3, figsize=(style.PAPER_SPAN, min(style.MAX_HEIGHT, 1.1 + .21 * len(data))),
        sharey=True, layout="constrained", gridspec_kw={"width_ratios": [2.2, 0.55, 1]})
    p_axis.set_axis_off()
    p_axis.set_title("Holm p", fontsize=7)
    significant = data.p_holm.lt(0.05)
    for i, row in data.iterrows():
        color = style.CD_SIGNIFICANT_COLOR if significant[i] else style.MEDIAN_COLOR
        ax.hlines(i, row.low, row.high, color=color, linewidth=1)
        ax.scatter(row.estimate, i, s=18, color=color, marker="D" if significant[i] else "o", zorder=3)
        if "mean_low" in data:
            ax.hlines(i + 0.22, row.mean_low, row.mean_high, color=style.NON_TEXT_COLOR, linewidth=0.7)
            ax.scatter(row["mean"], i + 0.22, s=13, edgecolors=style.NON_TEXT_COLOR, facecolors="none",
                       linewidths=0.8, zorder=3)
        label = "<0.001" if row.p_holm < .001 else f"{row.p_holm:.3f}"
        p_axis.text(0.5, i, label, transform=p_axis.get_yaxis_transform(),
                    fontsize=7, va="center", ha="center", color=color)
    ax.axvline(0, color=style.NON_TEXT_COLOR, linewidth=0.8)
    labels = []
    for contrast in data.contrast:
        predictor, sep, comparison = contrast.partition(": ")
        labels.append(f"{style.PREDICTOR_LABELS.get(predictor, predictor)} · {comparison}" if sep else contrast)
    ax.set_yticks(y, labels, fontsize=7)
    ax.set_ylim(len(data) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    # Separate the three input comparisons, each repeated for the four predictors.
    owners = [c.partition(": ")[2] for c in data.contrast]
    for i in range(1, len(owners)):
        if owners[i] != owners[i - 1]:
            for axis in (ax, bar):
                axis.axhline(i - 0.5, color=style.GRID_COLOR, linewidth=0.8)
    headroom = "score_type" in data and data.score_type.eq("headroom_normalised_gain").all()
    ax.set_xlabel("Difference in share of gap closed" if headroom else "Paired effect", fontsize=7)
    layout.light_grid(ax)
    # The two ends of EFFECT_CMAP (BrBG): brown = second arm better, teal = first arm better.
    colors = ("#A6611A", style.MISSING_COLOR, "#018571")
    left = np.zeros(len(data))
    for column, color in zip(("p_left", "p_rope", "p_right"), colors):
        bar.barh(y, data[column], left=left, height=0.55, color=color)
        left += data[column].to_numpy(float)
    bar.set_xlim(0, 1)
    bar.set_xlabel("Posterior probability", fontsize=7)
    bar.tick_params(axis="y", length=0)
    fig.legend(handles=[Patch(color=colors[0], label="second arm better"), Patch(color=colors[1], label="practically equivalent"),
                        Patch(color=colors[2], label="first arm better")],
               loc="outside lower center", ncols=3, fontsize=7, frameon=False)
    ropes = data["rope"].dropna().unique() if "rope" in data else []
    rope = f" (±{ropes[0]:g})" if len(ropes) == 1 else ""
    count = f" across {int(data.datasets.iloc[0])} datasets" if "datasets" in data and data.datasets.nunique() == 1 else ""
    amendment = " The reanalysis retains every positive baseline gap." if "headroom_rule" in data else ""
    return fig, "confirmatory_family", (
        f"All {len(data)} planned comparisons{count}.{amendment} Filled markers give the median paired dataset "
        "difference. Hollow circles give the paired mean where supplied. Positive values favour the first arm. Lines are 95% "
        "dataset-bootstrap percentile intervals. Red diamonds mark two-sided Wilcoxon tests with "
        "Holm-adjusted p < 0.05 across the full family. The bars give Bayesian signed-rank posterior "
        f"probabilities below, within and above the region of practical equivalence{rope}."
    )


# ------------------------------------------------------------------- study status (evidence map)

STAGES = (
    # group, stage, research question / role, owning notebook
    ("Preparation", "0", "Runtime qualification before extraction", "general/0"),
    ("Preparation", "FC", "Decision and encoder feature creation", "general/2_feature_creation"),
    ("RQ1 · Group A", "A0", "Replay, geometry and answer-meaning pilots", "A/A0"),
    ("RQ1 · Group A", "A1", "Outputs, confidence and agreement", "A/A1"),
    ("RQ1 · Group A", "A2", "Presentation and answer meaning", "A/A2"),
    ("RQ1 · Group A", "A3", "Geometry against frozen encoders", "A/A3"),
    ("RQ2 · Group B", "B0", "Gate: predictor contracts and full-fold profiles", "B/B0"),
    ("RQ2 · Group B", "B1", "Decision features in fixed predictors", "B/B1"),
    ("RQ2 · Group B", "B2", "Against frozen embeddings", "B/B2"),
    ("RQ2 · Group B", "B3", "Against label-trained TAR and classifiers", "B/B3"),
    ("RQ2 · Group B", "B4", "Native systems and optional paired gains", "B/B4"),
    ("RQ2 · Group B", "B5", "Amount of labelled training data", "B/B5"),
    ("RQ2 · Group B", "B6", "When answers help (base analysis)", "B/B6"),
    ("RQ2 · Group B", "12", "Confirmatory family: 12 primary contrasts", "general/4_synthesis"),
)


def _read(reader):
    """Run one evidence reader; an unreadable source is shown as such, never as a result."""
    try:
        return reader()
    except Exception as error:  # noqa: BLE001 - reported in the status table, not hidden
        return "waiting", f"source not readable here ({type(error).__name__})"


def _native_status(frames):
    """Report controls and matched increments separately, including for a control-only export."""
    import pandas as pd

    from decisionlift.evaluations.common.cohorts import comparison_plan

    expected = {(arm["dataset_id"], arm["model"], arm["provider"])
                for arm in comparison_plan() if arm["phase"] == "B4"}
    controls = {(dataset, model) for dataset, model, provider in expected if provider is None}
    pairs = {key for key in expected if key[2] is not None}
    folds = frames.get("folds", pd.DataFrame())
    done = set()
    if not folds.empty:
        from decisionlift.evaluations.common.endpoints import HEADLINES

        mask = (folds.feature_set.eq("original_features") & folds.phase.eq("B4")
                & folds.metric.astype(str).eq(folds.task_type.astype(str).map(HEADLINES)) & np.isfinite(folds.value))
        for key, part in folds[mask].groupby(["dataset_id", "model_id"], observed=True):
            if sorted(part.outer_fold) == list(range(5)):
                done.add(key)
    gains = frames.get("native_decision_gains", pd.DataFrame())
    matched = set()
    if not gains.empty:
        matched = set(gains.loc[np.isfinite(gains.gain), ["dataset_id", "model_id", "provider"]]
                      .itertuples(index=False, name=None))
    evidence = f"{len(done & controls)}/{len(controls)} controls"
    if matched:
        evidence += f" · {len(pairs & matched)}/{len(pairs)} optional paired gains"
    return ("verified" if controls and controls <= done else "partial", evidence)


def _export(exports, study):
    row = exports[exports.study.eq(study)]
    if row.empty:
        return "waiting", "no export registered"
    row = row.iloc[0]
    if str(row.status).startswith("verified"):
        if study == "B4":
            return _native_status(exports.attrs.get("frames", {}).get(study, {}))
        if study == "B5" and isinstance(row.get("note"), str) and row.note.startswith("B5 version"):
            return "verified", f"{row.note} · verified export · {str(row.created_utc)[:10]}"
        if study == "A2":
            from decisionlift.api import analysis_entries, load_yaml
            from decisionlift.evaluations.common.cohorts import decision_roster

            expected = {(entry["id"], provider) for entry in analysis_entries(load_yaml("B1"))
                        for provider in decision_roster()}
            sources = exports.attrs.get("frames", {}).get(study, {}).get("sources")
            observed = (set(sources[["dataset", "provider"]].itertuples(index=False, name=None))
                        if sources is not None and not sources.empty else set())
            complete = len(expected & observed)
            return ("verified" if expected and complete == len(expected) else "partial",
                    f"{complete}/{len(expected)} model–dataset runs in verified export")
        return "verified", f"verified export · {str(row.created_utc)[:10]}"
    if row.status == "awaiting_export":
        return "waiting", "awaiting result export"
    return "partial", str(row.status).replace("_", " ")


def _b0_status(predictors, profiles):
    passed, required = int(profiles.passed.sum()), int(profiles.required.sum())
    contracts = int(predictors.contract_passed.sum())
    earlier = int((predictors.current_evaluation_identity.eq(False) & ~predictors.contract_passed &
                   predictors.contract_status.eq("predictor_contracts_passed_requires_full_fold_profile")).sum())
    via_bridge = int(predictors.profiles_via_bridge.sum()) if "profiles_via_bridge" in predictors else 0
    label = "Compatible" if via_bridge else "Current"
    evidence = f"{label} {contracts}/{len(predictors)} contracts, {passed}/{required} profiles"
    if via_bridge:
        evidence += f" · {via_bridge} from compatible runs"
    current = predictors.current_evaluation_identity.eq(True)
    failures = int((current & predictors.contract_status.eq("failed")).sum())
    if failures:
        evidence += f" · {failures} failed"
    pending = []
    if "qualification" in predictors:
        pending = predictors.model[predictors.qualification.ne("qualified")].tolist()
        if pending:
            evidence += f" · pending qualification: {', '.join(pending)}"
    if required and passed == required and contracts == len(predictors) and contracts and not pending:
        return "verified", evidence
    if earlier:
        return "partial", evidence + f" · {earlier} prior contract" + ("s" if earlier != 1 else "")
    return ("partial" if passed or contracts or current.any() else "waiting"), evidence
