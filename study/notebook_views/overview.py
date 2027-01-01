"""Cross-study overview figures for `general/4_synthesis` (no letter-synthesis panels redrawn)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from decisionlift.reporting import layout, style

COMPARISON_TITLES = {
    "decision vs no text": ("Answers vs no text", style.NON_TEXT_COLOR),
    "decision vs frozen E5-small": ("Answers vs frozen E5", style.FROZEN_COLOR),
    "decision vs fine-tuned E5-small": ("Answers vs tuned E5", style.TUNED_COLOR),
}


def confirmatory_forest(results):
    """The planned contrasts, one panel per comparison so each keeps a readable scale.

    ``results`` columns: contrast ("predictor: comparison"), estimate, low, high, p_holm.
    """
    if results is None or results.empty:
        return None
    parts = results.contrast.str.partition(": ")
    data = results.assign(predictor=parts[0], comparison=parts[2].where(parts[2].ne(""), parts[0]))
    comparisons = list(dict.fromkeys(data.comparison))
    predictors = list(dict.fromkeys(data.predictor))
    fig, axes = plt.subplots(1, len(comparisons), squeeze=False, sharey=True,
                             figsize=(style.PAPER_SPAN, 1.05 + .27 * len(predictors)))
    for ax, comparison in zip(axes[0], comparisons):
        rows = data[data.comparison.eq(comparison)].set_index("predictor").reindex(predictors)
        title, color = COMPARISON_TITLES.get(comparison, (comparison, style.MEDIAN_COLOR))
        y = np.arange(len(predictors))
        for i in y[::2]:
            ax.axhspan(i - .5, i + .5, color=style.FAINT_COLOR, lw=0, zorder=-2)
        ax.axvline(0, color=style.MEDIAN_COLOR, lw=.8, zorder=1)
        ax.hlines(y, rows.low, rows.high, color=color, lw=1.5, zorder=2)
        significant = rows.p_holm.lt(.05).to_numpy()
        ax.scatter(rows.estimate, y, s=28, facecolors=np.where(significant, color, "white"), edgecolors=color,
                   linewidths=1.2, zorder=3)
        for i, p in enumerate(rows.p_holm):
            label = "—" if not np.isfinite(p) else "p < 0.001" if p < .001 else f"p = {p:.2f}"
            ax.text(1.02, i, label, transform=ax.get_yaxis_transform(), fontsize=7, va="center",
                    color=style.MEDIAN_COLOR)
        ax.set_title(title, fontsize=8.5)
        ax.locator_params(axis="x", nbins=4)
        ax.tick_params(axis="both", labelsize=7.5, length=0)
        ax.spines["left"].set_visible(False)
        layout.light_grid(ax)
    axes[0, 0].set_yticks(range(len(predictors)), [style.PREDICTOR_LABELS.get(p, p) for p in predictors])
    axes[0, 0].set_ylim(len(predictors) - .5, -.5)
    headroom = "score_type" in data and data.score_type.eq("headroom_normalised_gain").all()
    fig.supxlabel("Difference in share of the gap to a perfect score closed" if headroom else "Paired effect",
                  fontsize=8)
    count = f" across {int(data.datasets.iloc[0])} datasets" if "datasets" in data and data.datasets.nunique() == 1 else ""
    return fig, "confirmatory_family", (
        f"All {len(data)} planned comparisons{count}. Points give the median paired difference over datasets and "
        "lines 95% intervals from resampling datasets. Positive values favour the answers. Arms with answers use "
        "the median over the 16 decision models. Labels give two-sided Wilcoxon p-values with a Holm correction "
        "over the full family. Filled points have p < 0.05. Horizontal scales differ between panels.")


# ------------------------------------------------------------------- study status (evidence map)

STAGES = (
    # group, stage, research question / role, owning notebook
    ("Preparation", "0", "Runtime qualification before extraction", "general/0"),
    ("Preparation", "FC", "Decision and encoder feature creation", "general/2_feature_creation"),
    ("RQ1 · Group A", "A0", "Replay, geometry and answer-meaning pilots", "A/A0"),
    ("RQ1 · Group A", "A1", "Outputs, confidence and agreement", "A/A1"),
    ("RQ1 · Group A", "A2", "Presentation and answer meaning", "A/A2"),
    ("RQ1 · Group A", "A3", "Geometry against frozen encoders", "A/A3"),
    ("RQ2 · Group B", "B0", "Eligibility recorded for the original runs", "B/B0"),
    ("RQ2 · Group B", "B0 · next run", "Eligibility of this checkout for new fits", "B/B0"),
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
