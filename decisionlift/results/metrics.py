"""Shared numerical rules for DecisionLift's public scores and study analyses."""

import numpy as np

MINIMUM_HEADROOM = 0.02


def dataset_bootstrap(values, *, resamples: int, seed: int | np.random.Generator, statistic=np.mean, level: float = .95):
    """Percentile interval resampling finite, equally weighted dataset measurements."""
    if resamples < 1 or not 0 < level < 1:
        raise ValueError("A bootstrap requires positive draws and a confidence level between zero and one")
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan, np.nan
    indices = np.random.default_rng(seed).integers(0, len(values), (resamples, len(values)))
    draws = statistic(values[indices], axis=1)
    tail = .025 if level == .95 else (1 - level) / 2
    low, high = np.quantile(draws, (tail, 1 - tail))
    return float(low), float(high)


def headroom_share(augmented, baseline):
    """Report the fraction of available improvement only with at least 0.02 headroom."""
    augmented, baseline = np.broadcast_arrays(np.asarray(augmented, float), np.asarray(baseline, float))
    result = np.full(baseline.shape, np.nan)
    eligible = np.isfinite(augmented) & np.isfinite(baseline) & (baseline <= 1.0 - MINIMUM_HEADROOM)
    return np.divide(augmented - baseline, 1.0 - baseline, out=result, where=eligible)
