"""Shared numerical rules for DecisionLift's public scores and study analyses: metric ranges,
the one bootstrap helper and the headroom rule."""

import math

import numpy as np

# Strict lower bound. Keep the public constant for clients that describe the score.
MINIMUM_HEADROOM = 0.0
HEADROOM_RULE = "positive_gap_v2"

INF = float("inf")
#: Admissible range of every metric with a definition-fixed range. Record validation and
#: the results CI refuse a stored value outside it; metrics not listed are unrestricted.
METRIC_RANGES = {
    **{name: (0.0, 1.0) for name in (
        "roc_auc", "roc_auc_ovr_macro", "average_precision", "accuracy", "f1_macro", "classification_auc",
        "ece", "mean_top_probability", "mean_normalized_entropy", "consensus_agreement", "flip_rate",
        "mean_tv", "median_tv", "mean_tv_realigned", "median_tv_realigned", "mean_tv_unrealigned",
        "meaning_following_rate", "informative_rate", "neighbour_overlap", "chance_overlap", "coverage",
        "accepted")},
    **{name: (-1.0, 1.0) for name in ("spearman", "regression_spearman", "excess_tv", "overconfidence",
                                      "excess_over_a2_replay_tv", "kendall_tau")},
    "r2": (-INF, 1.0),
    "meaning_following_ratio": (-INF, 1.0),
    "log_loss": (0.0, INF),
    "brier": (0.0, 2.0),
    "gpu_seconds_per_1000_requests": (0.0, INF),
}


def range_problem(metric: str, value) -> str | None:
    """All scores must be finite or missing. Some metrics also have fixed bounds."""
    if value is None:
        return None
    if not math.isfinite(value):
        return f"Metric {metric} must be finite or null"
    bounds = METRIC_RANGES.get(metric)
    if bounds is None:
        return None
    low, high = bounds
    return None if low <= value <= high else f"Metric {metric} must lie in [{low}, {high}]"


def bootstrap_interval(values, *, resamples: int, seed: int | np.random.Generator, statistic=np.mean,
                       level: float = .95, finite_only: bool = True):
    """Percentile interval of `statistic` over units resampled with replacement.

    The one bootstrap of the framework: datasets for aggregate intervals, requests or texts
    within a dataset for per-dataset intervals. `values` is 1-D (one value per unit) or 2-D
    (one row per unit, e.g. paired differences); `statistic(draws, axis=1)` reduces a
    `(resamples, units[, ...])` array. Returns `(nan, nan)` below two units.
    """
    if resamples < 1 or not 0 < level < 1:
        raise ValueError("A bootstrap requires positive draws and a confidence level between zero and one")
    values = np.asarray(values, dtype=float)
    if finite_only:
        values = values[np.isfinite(values)] if values.ndim == 1 else values[np.isfinite(values).all(axis=1)]
    if len(values) < 2:
        return np.nan, np.nan
    indices = np.random.default_rng(seed).integers(0, len(values), (resamples, len(values)))
    draws = statistic(values[indices], axis=1)
    tail = .025 if level == .95 else (1 - level) / 2
    low, high = np.quantile(draws, (tail, 1 - tail))
    return float(low), float(high)


def dataset_bootstrap(values, *, resamples: int, seed: int | np.random.Generator, statistic=np.mean, level: float = .95):
    """Percentile interval resampling finite, equally weighted dataset measurements."""
    return bootstrap_interval(values, resamples=resamples, seed=seed, statistic=statistic, level=level)


def interval_entry(low, high, *, unit: str, resamples: int, seed: int, level: float = .95) -> dict | None:
    """The `ci` entry of a score configuration for a percentile bootstrap (None when undefined)."""
    if not (np.isfinite(low) and np.isfinite(high)):
        return None
    return {"lower": float(low), "upper": float(high), "level": level, "method": "percentile_bootstrap",
            "unit": unit, "resamples": int(resamples), "seed": int(seed)}


def headroom_eligible(baseline):
    """Include every finite baseline strictly below 1, however small the remaining gap.

    Every headroom-normalised gain (score records, leaderboard panels, Group B gains, B6 and the
    study's learner scores) uses this predicate or its complement `near_ceiling`, so a dataset is
    eligible in one table exactly when it is eligible in every other. Works on scalars, arrays,
    Series and DataFrames (a missing baseline is neither eligible nor near the ceiling).
    """
    values = baseline.astype(float) if hasattr(baseline, "astype") else np.asarray(baseline, float)
    return np.isfinite(values) & (values < 1.0 - MINIMUM_HEADROOM)


def near_ceiling(baseline):
    """Compatibility flag for a finite baseline with no positive gap left."""
    values = baseline.astype(float) if hasattr(baseline, "astype") else np.asarray(baseline, float)
    return np.isfinite(values) & (values >= 1.0 - MINIMUM_HEADROOM)


def headroom_share(augmented, baseline):
    """Divide the raw gain by each positive gap, with no clipping or stabilising constant."""
    augmented, baseline = np.broadcast_arrays(np.asarray(augmented, float), np.asarray(baseline, float))
    result = np.full(baseline.shape, np.nan)
    eligible = np.isfinite(augmented) & headroom_eligible(baseline)
    return np.divide(augmented - baseline, 1.0 - baseline, out=result, where=eligible)
