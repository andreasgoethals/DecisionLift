"""Headline utility of decision models, from score records only (configured per suite).

The suite declares the following choices and their review status in `headline`.

* the paired gain: a decision model's features added to the SAME predictor, against that
  predictor's `baseline_arm` (identical text-availability flags, no decision block), as a share
  of the baseline's headroom, `(S_decision - S_baseline) / (1 - S_baseline)`, on five-fold means
  of the task's headline metric (ROC-AUC, macro one-vs-rest ROC-AUC or R²);
* the prespecified predictor set. The paper uses the same four learners for every decision
  model. Other suites may explicitly choose the exploratory structured-score selection rule;
* the primary utility: the gain averaged over the strong predictors, then over datasets with
  equal weight, with a percentile bootstrap interval over datasets.

Robustness views (never the headline): the full model x predictor matrix (weak predictors
appear only here), Kendall tau-b agreement of the model ranking between predictors, and the
share of datasets on which the model's best augmented score beats the best structured-only
system. Secondary: gain over a frozen-embedding reference and the share of the label-trained
(TAR) gain recovered. Elo is optional through a pluggable function (`elo: module:function`).
"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd

from decisionlift.results.metrics import headroom_eligible, headroom_share
from decisionlift.results.scoring import COMPARISON_FIELDS, HEADLINE_METRICS

SCORE_COLUMNS = ["evaluation", "kind", "component", "dataset", "arm", "predictor", "variant", "score"]
PROPOSED = "proposed_pending_owner_confirmation"


def bootstrap_ci(values, *, resamples: int = 2000, seed: int = 0, level: float = 0.95):
    """Percentile interval of the mean over resampled datasets (NaN below two values).

    The suite's `headline.interval` fixes `resamples` and `seed` (0) for public leaderboards, a
    seed separate from the study's Group B `gains.SEED`; both are part of the released recipe.
    """
    from decisionlift.results.metrics import dataset_bootstrap

    return dataset_bootstrap(values, resamples=resamples, seed=seed, level=level)


def _comparison(configuration):
    """The split and predictor-checkpoint identity shared by a configuration's folds, if recorded."""
    found = {tuple((k, f.get(k)) for k in COMPARISON_FIELDS)
             for f in configuration.per_fold if isinstance(f, dict)}
    if len(found) > 1:
        raise ValueError("Mixed split or predictor-checkpoint identity across folds")
    if not found:
        return None
    identity = {k: v for k, v in found.pop() if v is not None}
    return "|".join(f"{k}={v}" for k, v in sorted(identity.items())) or None


def _require_same_comparison(merged, left, right, what):
    """Refuse pairs whose recorded split or predictor-checkpoint identities differ."""
    if left in merged and right in merged:
        known = merged[left].notna() & merged[right].notna()
        if (merged[left].isna() != merged[right].isna()).any() or (known & merged[left].ne(merged[right])).any():
            raise ValueError(f"{what} differ in split or predictor-checkpoint identity")


def _identity(frame):
    return ["comparison"] if "comparison" in frame else []


def headline_scores(records, task_types: dict) -> pd.DataFrame:
    """One row per (evaluation, component, dataset, arm, predictor, variant) with the headline
    metric of the dataset's task (records without it contribute nothing). A `comparison`
    column carries the folds' split and predictor-checkpoint identity when recorded."""
    rows = []
    for record in records:
        metric = HEADLINE_METRICS.get(task_types.get(record.dataset.name))
        if metric is None:
            continue
        for c in record.configurations:
            value = c.metrics.get(metric)
            if c.status == "ok" and isinstance(value, (int, float)) and c.predictor is not None:
                rows.append({"evaluation": record.evaluation, "kind": record.component.kind,
                             "component": record.component.name, "dataset": record.dataset.name,
                             "arm": c.arm, "predictor": c.predictor, "variant": c.feature_set,
                             "score": float(value), "comparison": _comparison(c)})
    return pd.DataFrame(rows, columns=[*SCORE_COLUMNS, "comparison"])


def _arm(scores, evaluation, arm, variant=None, component=None):
    part = scores[(scores.evaluation == evaluation) & (scores.arm == arm)]
    part = part[part.variant.isna()] if variant is None else part[part.variant == variant]
    return part if component is None else part[part.component == component]


def _wide(frame, values, index="dataset", columns="predictor"):
    """`frame.pivot`, but a repeated (index, column) pair is a clear error, never aggregated."""
    repeated = frame[frame.duplicated([index, columns], keep=False)]
    if not repeated.empty:
        pairs = sorted({(str(a), str(b)) for a, b in zip(repeated[index], repeated[columns])})
        shown = ", ".join(f"({a}, {b})" for a, b in pairs[:10]) + (" ..." if len(pairs) > 10 else "")
        raise ValueError(f"Duplicate {values} rows for ({index}, {columns}): {shown}; "
                         "each pair must come from exactly one score record")
    return frame.pivot(index=index, columns=columns, values=values)


def paired_gains(scores: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Per decision model, predictor and dataset: headroom-normalised gain over the baseline."""
    columns = ["component", "predictor", "dataset", "score", "baseline", "raw_gain", "gain"]
    evaluation = config["evaluation"]
    decision = _arm(scores, evaluation, config["decision_arm"])
    decision = decision[decision.kind == "decision"]
    identity = ["comparison"] if "comparison" in scores else []
    baseline = _arm(scores, evaluation, config["baseline_arm"])[["predictor", "dataset", "score", *identity]]
    if decision.empty or baseline.empty:
        return pd.DataFrame(columns=columns)
    if baseline.duplicated(["predictor", "dataset"]).any():
        raise ValueError("Several baseline scores for one predictor and dataset")
    if decision.duplicated(["component", "predictor", "dataset"]).any():
        raise ValueError("Several decision scores for one component, predictor and dataset")
    merged = decision.merge(baseline.rename(columns={"score": "baseline", "comparison": "baseline_comparison"}),
                            on=["predictor", "dataset"], validate="many_to_one")
    _require_same_comparison(merged, "comparison", "baseline_comparison", "A decision arm and its baseline")
    merged["raw_gain"] = merged.score - merged.baseline
    merged["gain"] = headroom_share(merged.score.to_numpy(), merged.baseline.to_numpy())
    return merged[columns + identity].reset_index(drop=True)


def strong_predictors(scores: pd.DataFrame, config: dict) -> tuple[list[str], str]:
    """The strong predictor set and how it was chosen (`structured_mean` or `declared_candidates`)."""
    rule = config["strong_predictors"]
    candidates = list(rule["candidates"])
    if not candidates or len(candidates) != len(set(candidates)):
        raise ValueError("The headline needs distinct, explicitly named predictors")
    if rule.get("rule") == "fixed":
        return candidates, "fixed"
    if rule.get("rule") != "top_k_structured_mean":
        raise ValueError(f"Unknown strong-predictor rule {rule.get('rule')!r}")
    structured = _arm(scores, config["evaluation"], rule["structured_arm"])
    if structured.empty:
        return list(rule["candidates"]), "declared_candidates"
    panel = _wide(structured, "score")
    # Keep the declared candidates until every candidate predictor has a common comparison panel.
    required = config.get("expected_datasets")
    if required:
        panel = panel.reindex(required)
    panel = panel.dropna(axis=1)
    if panel.shape[1] < int(rule["k"]) or not set(rule["candidates"]) <= set(panel):
        return list(rule["candidates"]), "declared_candidates"
    means = panel[candidates].mean().sort_values(ascending=False, kind="mergesort")
    return list(means.index[: int(rule["k"])]), "structured_mean"


def primary_utility(gains: pd.DataFrame, strong: list[str], interval: dict) -> pd.DataFrame:
    columns = ["component", "utility", "ci_low", "ci_high", "datasets", "strong_predictors_used"]
    part = gains[gains.predictor.isin(strong)]
    if part.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for component, group in part.groupby("component", sort=True):
        # A partial predictor grid otherwise changes the estimand as results arrive.
        per_dataset = _wide(group, "gain").reindex(
            columns=strong).dropna().mean(axis=1)
        low, high = bootstrap_ci(per_dataset.to_numpy(), resamples=int(interval.get("resamples", 2000)),
                                 seed=int(interval.get("seed", 0)), level=float(interval.get("level", 0.95)))
        rows.append({"component": component, "utility": float(np.nanmean(per_dataset)) if len(per_dataset) else np.nan,
                     "ci_low": low, "ci_high": high, "datasets": int(per_dataset.notna().sum()),
                     "strong_predictors_used": ",".join(strong) if len(per_dataset) else ""})
    return pd.DataFrame(rows, columns=columns)


def relative_panel(gains: pd.DataFrame, ranked, predictors) -> tuple[pd.DataFrame, pd.Series]:
    """Secondary sensitivity check on one fixed, complete roster.

    Rescale within each dataset and predictor. Missing, near-ceiling, tied or unequal
    controls cannot define a range. A dataset enters the summary only when every
    declared predictor has a range for all ranked models. No rounding before scaling.
    """
    frame = gains.assign(relative=np.nan)
    roster = set(ranked)
    predictors = list(dict.fromkeys(predictors))
    empty = pd.Series(dtype=float, name="relative_score")
    if len(roster) < 2 or not predictors or frame.empty:
        return frame, empty
    measured = frame[frame.component.isin(roster)]
    for _, block in measured.groupby(["dataset", "predictor"], sort=False):
        if (len(block) != len(roster) or set(block.component) != roster
                or not np.isfinite(block[["baseline", "raw_gain", "gain"]].astype(float)).all().all()
                or block.baseline.nunique() != 1):
            continue
        lo, hi = block.raw_gain.min(), block.raw_gain.max()
        if hi > lo:
            frame.loc[block.index, "relative"] = (block.raw_gain - lo) / (hi - lo)
    rows = frame[frame.relative.notna() & frame.predictor.isin(predictors)]
    if rows.empty:
        return frame, empty
    panel = rows.pivot(index=["component", "dataset"], columns="predictor", values="relative")
    values = panel.reindex(columns=predictors).dropna().mean(axis=1)
    return frame, values.groupby(level="component").mean().rename("relative_score")


def predictor_matrix(gains: pd.DataFrame) -> pd.DataFrame:
    """Mean gain over datasets for every model x predictor (strong and weak predictors)."""
    if gains.empty:
        return pd.DataFrame(columns=["component", "predictor", "gain", "datasets"])
    out = gains.groupby(["component", "predictor"]).agg(gain=("gain", "mean"), datasets=("gain", "count"))
    return out.reset_index()


def rank_agreement(matrix: pd.DataFrame) -> pd.DataFrame:
    """Kendall tau-b between the model rankings of every pair of predictors."""
    columns = ["predictor_a", "predictor_b", "kendall_tau", "models"]
    if matrix.empty or matrix["predictor"].nunique() < 2:
        return pd.DataFrame(columns=columns)
    try:
        from scipy.stats import kendalltau
    except ImportError as exc:
        raise ImportError("Predictor rank comparisons require decisionlift[evaluation]") from exc

    wide = _wide(matrix, "gain", index="component")
    rows = []
    names = list(wide.columns)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = wide[[a, b]].dropna()
            tau = kendalltau(both[a], both[b]).statistic if len(both) >= 2 else np.nan
            rows.append({"predictor_a": a, "predictor_b": b, "kendall_tau": float(tau), "models": len(both)})
    return pd.DataFrame(rows, columns=columns)


def beats_best_structured(scores: pd.DataFrame, config: dict) -> pd.Series:
    """Share of datasets where the model's best augmented score beats the best structured-only one."""
    structured = _arm(scores, config["evaluation"], config["strong_predictors"]["structured_arm"])
    decision = _arm(scores, config["evaluation"], config["decision_arm"])
    decision = decision[decision.kind == "decision"]
    if structured.empty or decision.empty:
        return pd.Series(dtype=float)
    predictors = config["strong_predictors"]["candidates"]
    expected = config.get("expected_datasets")
    base = _wide(structured, "score").reindex(columns=predictors)
    if expected:
        base = base.reindex(expected)
    if base.empty or base.isna().any().any():
        return pd.Series(dtype=float)
    best = base.max(axis=1)
    result = {}
    for component, group in decision.groupby("component"):
        panel = _wide(group, "score").reindex(
            index=best.index, columns=predictors)
        if panel.notna().all().all():
            if "comparison" in scores:
                on = ["dataset", "predictor"]
                relevant = group[group.dataset.isin(best.index) & group.predictor.isin(predictors)]
                matched = relevant.merge(structured[on + ["comparison"]], on=on,
                                         suffixes=("", "_structured"), validate="one_to_one")
                _require_same_comparison(matched, "comparison", "comparison_structured",
                                         "Decision and structured control")
            result[component] = float((panel.max(axis=1) > best).mean())
    return pd.Series(result, dtype=float)


def reference_gain(scores: pd.DataFrame, gains: pd.DataFrame, strong: list[str], reference: dict,
                   expected=None, *, counts: bool = False):
    """Gain of the decision arm over a reference arm (e.g. frozen embeddings), strong predictors.

    Per dataset: the mean over the strong predictors of the headroom share that the decision arm
    closes over the reference arm; then the equal-dataset mean. A dataset whose reference leaves
    less than the minimum headroom on a strong predictor is excluded by the released rule
    (`metrics.near_ceiling`) and counted, never dropped silently. With `expected`, a component
    lacking a decision or reference score on an expected dataset has no value.
    `counts=True` returns a frame with the gain, the datasets used and the near-ceiling exclusions.
    """
    from decisionlift.results.metrics import near_ceiling

    ref = _arm(scores, reference["evaluation"], reference["arm"], reference.get("variant"),
               reference.get("component"))[["predictor", "dataset", "score", *_identity(scores)]]
    part = gains[gains.predictor.isin(strong)]
    columns = ["gain", "datasets", "near_ceiling_datasets"]
    if ref.empty or part.empty:
        return pd.DataFrame(columns=columns, dtype=float) if counts else pd.Series(dtype=float)
    merged = part.merge(ref.rename(columns={"score": "reference", "comparison": "reference_comparison"}),
                        on=["predictor", "dataset"], validate="many_to_one")
    _require_same_comparison(merged, "comparison", "reference_comparison", "A decision arm and its reference")
    merged["over"] = headroom_share(merged.score.to_numpy(), merged.reference.to_numpy())
    rows = {}
    for component, group in merged.groupby("component"):
        observed = _wide(group, "reference").reindex(columns=strong)
        decided = _wide(group, "score").reindex(columns=strong)
        if expected:
            observed, decided = observed.reindex(expected), decided.reindex(expected)
            if observed.isna().any().any() or decided.isna().any().any():
                continue
        ceiling = near_ceiling(observed).any(axis=1)
        panel = _wide(group, "over").reindex(
            index=observed.index, columns=strong)
        used = panel.loc[~ceiling].dropna()
        rows[component] = {"gain": used.mean(axis=1).mean() if len(used) else np.nan,
                           "datasets": len(used), "near_ceiling_datasets": int(ceiling.sum())}
    table = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
    return table if counts else table["gain"].astype(float)


def tar_share(scores: pd.DataFrame, gains: pd.DataFrame, strong: list[str], reference: dict,
              config: dict) -> pd.Series:
    """Mean raw decision gain / mean raw label-trained (TAR) gain, strong predictors and datasets."""
    tar = _arm(scores, reference["evaluation"], reference["arm"], reference.get("variant"),
               reference.get("component"))[["predictor", "dataset", "score", *_identity(scores)]]
    baseline = _arm(scores, config["evaluation"], config["baseline_arm"])[
        ["predictor", "dataset", "score", *_identity(scores)]]
    part = gains[gains.predictor.isin(strong)]
    if tar.empty or baseline.empty or part.empty:
        return pd.Series(dtype=float)
    tar = tar.merge(baseline.rename(columns={"score": "baseline", "comparison": "baseline_comparison"}),
                    on=["predictor", "dataset"], validate="one_to_one")
    _require_same_comparison(tar, "comparison", "baseline_comparison", "A label-trained reference and its baseline")
    tar["tar_gain"] = tar.score - tar.baseline
    merged = part.merge(tar[["predictor", "dataset", "tar_gain"]], on=["predictor", "dataset"])
    out = {}
    for component, group in merged.groupby("component"):
        raw = _wide(group, "raw_gain").reindex(columns=strong)
        reference_gain = _wide(group, "tar_gain").reindex(columns=strong)
        expected = config.get("expected_datasets")
        if expected:
            raw, reference_gain = raw.reindex(expected), reference_gain.reindex(expected)
            if raw.isna().any().any() or reference_gain.isna().any().any():
                continue
        common = raw.notna().all(axis=1) & reference_gain.notna().all(axis=1)
        denominator = reference_gain.loc[common].mean(axis=1).mean()
        out[component] = raw.loc[common].mean(axis=1).mean() / denominator if denominator > 0 else np.nan
    return pd.Series(out, dtype=float)


def elo(scores: pd.DataFrame, config: dict):
    """The optional pluggable Elo function (`module:function`), or None when not configured."""
    target = config.get("elo")
    if not target:
        return None
    module, _, name = str(target).partition(":")
    return getattr(importlib.import_module(module), name)(scores)


def utility_panel(scores, gains, strong, config):
    """Publish a utility only on the complete panel defined by structured controls."""
    table = primary_utility(gains, strong, config.get("interval", {}))
    expected = config.get("expected_datasets")
    if expected:
        # The comparison panel depends only on the structured controls. A submission cannot
        # gain a rank by returning predictions for its easiest datasets first.
        base = _arm(scores, config["evaluation"], config["baseline_arm"])
        controls = _wide(base, "score").reindex(
            index=expected, columns=strong)
        known = controls.notna().all().all()
        eligible = headroom_eligible(controls).all(axis=1)
        table["eligible_datasets"] = int(eligible.sum()) if known else np.nan
        table["observed_utility"] = table.utility
        complete = table.datasets.eq(int(eligible.sum())) & bool(known) & table.datasets.gt(0)
        table["coverage_status"] = np.where(complete, "complete", "partial")
        table.loc[~complete, ["utility", "ci_low", "ci_high"]] = np.nan
        table.loc[~complete, "strong_predictors_used"] = ""
    return table


def leaderboard(scores: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, dict]:
    """Primary utility with interval, robustness and secondary views per decision model."""
    if not config.keys() - {"expected_datasets"}:
        gains = pd.DataFrame(columns=["component", "predictor", "dataset", "score", "baseline", "raw_gain", "gain"])
        matrix = predictor_matrix(gains)
        return primary_utility(gains, [], {}), {
            "status": "not_configured", "strong_predictors": [], "strong_predictor_rule": None,
            "mean_kendall_tau": None, "gains": gains, "matrix": matrix, "rank_agreement": rank_agreement(matrix),
        }
    if expected := config.get("expected_datasets"):
        if len(set(expected)) != len(expected):
            raise ValueError("Duplicate dataset in the expected comparison panel")
        scores = scores[scores.dataset.isin(expected)]
    strong, chosen = strong_predictors(scores, config)
    gains = paired_gains(scores, config)
    table = utility_panel(scores, gains, strong, config)
    matrix = predictor_matrix(gains)
    if expected and not matrix.empty:
        controls = _arm(scores, config["evaluation"], config["baseline_arm"])
        controls = _wide(controls, "score").reindex(expected)
        needed = headroom_eligible(controls).sum().where(controls.notna().all())
        matrix = matrix[matrix.datasets.eq(matrix.predictor.map(needed))]
    if "coverage_status" in table:
        # Robustness views compare complete submissions only, like the ranked utility.
        matrix = matrix[matrix.component.isin(table.loc[table.coverage_status.eq("complete"), "component"])]
    agreement = rank_agreement(matrix)
    secondary = config.get("secondary") or {}
    extra = {
        "beats_best_structured_rate": beats_best_structured(scores, config),
        "gain_over_frozen_embeddings": reference_gain(scores, gains, strong,
                                                      secondary.get("frozen_embeddings") or {}, expected)
        if secondary.get("frozen_embeddings") else pd.Series(dtype=float),
        "tar_gain_share": tar_share(scores, gains, strong, secondary["tar"], config)
        if secondary.get("tar") else pd.Series(dtype=float),
    }
    for name, series in extra.items():
        table[name] = table.component.map(series) if not table.empty else pd.Series(dtype=float)
    if "coverage_status" in table:
        table.loc[table.coverage_status != "complete", list(extra)] = np.nan
    tau = agreement.kendall_tau.dropna()
    context = {"status": config.get("status", PROPOSED), "strong_predictors": strong,
               "strong_predictor_rule": chosen, "mean_kendall_tau": float(tau.mean()) if not tau.empty else None,
               "elo": elo(scores, config) if not table.empty else None}
    if context["elo"] is not None:
        ratings = pd.Series(context["elo"], dtype=float)
        if not ratings.index.is_unique or not set(ratings.index) <= set(table.component) or not np.isfinite(ratings).all():
            raise ValueError("Elo ratings must map measured decision components to finite scores")
        table["elo"] = table.component.map(ratings)
        if "coverage_status" in table:
            table.loc[table.coverage_status.ne("complete"), "elo"] = np.nan
    return table, {"gains": gains, "matrix": matrix, "rank_agreement": agreement, **context}
