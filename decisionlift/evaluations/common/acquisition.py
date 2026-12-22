"""Cross-dataset prediction of marginal value using only observable row attributes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrainingPanel:
    """One labelled observation per row, regardless of the number of providers."""

    dataset_id: str
    x: np.ndarray
    gain: np.ndarray


def _training_arrays(panels, target, n_features):
    ids = {p.dataset_id for p in panels}
    if target in ids or len(ids) != len(panels) or len(ids) < 2:
        raise ValueError("Require distinct source datasets excluding the target")
    for p in panels:
        if (p.x.ndim != 2 or p.x.shape[1] != n_features or not len(p.x)
                or p.gain.shape != (len(p.x),)
                or not np.isfinite(p.x).all() or not np.isfinite(p.gain).all()):
            raise ValueError(f"{p.dataset_id}: invalid training observations")
    x = np.concatenate([p.x for p in panels])
    y = np.concatenate([p.gain for p in panels])
    # Each source table contributes the same mass despite very different row counts.
    w = np.concatenate([np.full(len(p.x), 1 / len(p.x)) for p in panels])
    return x, y, w


def predict_benefit(panels, target, x_target, *, seed, unweighted_estimator=None):
    """Fit once per target, predictor and view. Never pass the held-out gains.

    The default comparison uses equal dataset weights. An optional full-context
    estimator without sample-weight support is compared with a row-weighted
    ridge on exactly the same observations. It never replaces a missing CPU fit.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    if x_target.ndim != 2 or not len(x_target) or not np.isfinite(x_target).all():
        raise ValueError("Invalid pre-call features")
    x, y, w = _training_arrays(list(panels), target, x_target.shape[1])
    standard = StandardScaler().fit(x, sample_weight=w)
    train = standard.transform(x)
    test = standard.transform(x_target)
    ridge = Ridge(alpha=1.0).fit(train, y, sample_weight=w)
    # No internal random validation split across rows from the same table.
    trees = HistGradientBoostingRegressor(
        max_iter=60, max_leaf_nodes=15, min_samples_leaf=40, learning_rate=0.07,
        l2_regularization=1.0, early_stopping=False, random_state=seed,
    ).fit(x, y, sample_weight=w / w.mean())
    out = {"ridge": ridge.predict(test), "boosted": trees.predict(x_target)}
    if unweighted_estimator is not None:
        equal = StandardScaler().fit(x)
        reference = Ridge(alpha=1.).fit(equal.transform(x), y)
        out["ridge_row_weight"] = reference.predict(equal.transform(x_target))
        name, estimate = unweighted_estimator
        if name in out:
            raise ValueError("Repeated selector name")
        out[name] = np.asarray(estimate(x, y, x_target), dtype=float)
    if any(v.shape != (len(x_target),) or not np.isfinite(v).all() for v in out.values()):
        raise ValueError("Invalid held-out row scores")
    return out


def registered_regressor(name):
    """Explicit sensitivity analysis with a staged, pinned offline tabular regressor."""
    from types import SimpleNamespace

    import pandas as pd

    from decisionlift.evaluations.common.predictors import (
        estimator_factory,
        predictor_runtime_settings,
    )

    settings = predictor_runtime_settings(name)
    metadata = SimpleNamespace(task_type="regression", classes=(), target="benefit", text_columns=())
    make = estimator_factory(name, metadata, settings, allow_model_runs=True)

    def estimate(x, y, test):
        cols = [f"feature_{i}" for i in range(x.shape[1])]
        model = make()
        try:
            model.fit(pd.DataFrame(x, columns=cols), pd.Series(y, name="benefit"))
            return model.predict(pd.DataFrame(test, columns=cols))
        finally:
            model.close()

    return name, estimate


def quintiles(scores, gain, eligible):
    """Tie-neutral equal-mass bins of rows that actually require new requests.

    A tie spanning multiple bins contributes its mean to every occupied position.
    This is the exact expectation over random tie breaking, even for small folds.
    """
    scores = np.asarray(scores)[eligible]
    gain = np.asarray(gain)[eligible]
    if not len(scores):
        return []
    order = np.argsort(scores, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    counts = np.diff(np.r_[starts, len(scores)])
    means = np.add.reduceat(gain[order], starts) / counts
    ordered = np.repeat(means, counts)
    # Fractional boundary rows make each bin exactly 20% without dropping a remainder.
    edges = np.linspace(0, len(ordered), 6)
    sums = np.interp(edges, np.arange(len(ordered) + 1), np.r_[0., ordered.cumsum()])
    return np.diff(sums) / np.diff(edges)
