"""B6.2 pre-call forecasts for a new table and for omitting one text field.

The unlabeled candidate batch is visible before extraction. No answers, labels,
predictions or test scores enter its descriptors. The outcomes are the five-fold
B1 headroom share and B6's measured per-column refit losses, respectively.
Each predictor, decision model and view has its own fit. The common design
matrix lets us solve these independent regressions together.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from decisionlift.api import text_value
from decisionlift.evaluations.common.gains import task_family

LEVEL_TABLES = (
    "dataset_forecasts", "dataset_evaluation", "column_forecasts", "column_evaluation",
)
_PAIR = ["model_id", "provider"]
_FIELD = ["dataset_id", "text_column"]
_TEXT = ["log10_median_text_chars", "missing_text_share", "repeated_text_share"]


def _field_profiles(multiple):
    """Read only frozen local inputs, respecting the original text-column order."""
    from decisionlift.api import analysis_entries, load_dataset, load_yaml

    rows = []
    for entry in analysis_entries(load_yaml("B1")):
        key = entry["id"]
        if key not in multiple.index:
            continue
        data = load_dataset(entry, allow_download=False)
        meta = data.metadata
        check = multiple.loc[key]
        if (meta.dataset_id != key or meta.task_type != check.task_type
                or len(data.frame) != check.n_rows or len(meta.text_columns) != check.n_text_fields):
            raise ValueError(f"{key} does not match the B6 dataset description")
        features = data.features
        for j, name in enumerate(meta.text_columns):
            text = features[name].map(text_value).dropna().astype(str)
            rows.append({
                "dataset_id": key, "text_column": j, "column_name": name,
                "log10_median_text_chars": np.log10(max(1, text.str.len().median())) if len(text) else 0.0,
                "missing_text_share": 1 - len(text) / len(features),
                "repeated_text_share": text.duplicated(keep=False).mean() if len(text) else 0,
            })
    return pd.DataFrame(rows)


def _design(profiles):
    x = profiles[_TEXT].to_numpy(float)
    if not np.isfinite(x).all() or (x < 0).any() or (x[:, 1:] > 1).any():
        raise ValueError("Invalid pre-call text descriptors")
    return x


def _ridge(x, y, train, weights, alpha):
    """Training-only scaling. Each training dataset has total weight one."""
    w = weights[train]
    center = np.average(x[train], weights=w, axis=0)
    sd = np.sqrt(np.average((x[train] - center)**2, weights=w, axis=0))
    z = (x - center) / np.where(sd > 1e-12, sd, 1)
    offset = np.average(y[train], weights=w, axis=0)
    lhs = (z[train].T * w) @ z[train] + np.eye(z.shape[1]) * alpha
    rhs = (z[train].T * w) @ (y[train] - offset)
    return offset + z[~train] @ np.linalg.solve(lhs, rhs)


def _scores(true_diff, pred_diff):
    """Count half for forecast ties. Actual ties carry no ordering information."""
    wins = (1 + np.sign(true_diff) * np.sign(pred_diff)) / 2
    return np.where(true_diff == 0, np.nan, wins)


def _accuracy(total, count):
    return np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)


def _dataset_predictions(x, y, family, alpha):
    """LODO for errors. For ordering, refit with *both* compared datasets held out.

    Ranking predictions from different leave-one-out fits is misleading. Even
    a mean-only predictor ranks the held-out outcomes in exactly reverse order.
    """
    index = np.arange(len(y))
    weights = np.ones(len(y))
    for strategy, k in [("ridge", x.shape[1]), ("length", 1), ("mean", 0)]:
        def fit(train, size=k):
            if not size:
                return np.broadcast_to(y[train].mean(axis=0), ((~train).sum(), y.shape[1]))
            return _ridge(x[:, :size], y, train, weights, alpha)

        forecast = np.concatenate([fit(index != i) for i in index])
        wins = np.zeros_like(y)
        counts = np.zeros_like(y, dtype=int)
        within = np.zeros_like(y)
        matched = np.zeros_like(y, dtype=int)
        for i, j in combinations(index, 2):
            a, b = fit((index != i) & (index != j))
            pair = _scores(y[i] - y[j], a - b)
            wins[[i, j]] += np.nan_to_num(pair)
            counts[[i, j]] += np.isfinite(pair)
            # Diagnostic subset of exactly the same predictions, with no refitting.
            if family[i] == family[j]:
                within[[i, j]] += np.nan_to_num(pair)
                matched[[i, j]] += np.isfinite(pair)
        yield strategy, forecast, _accuracy(wins, counts), counts, _accuracy(within, matched), matched


def _grid(rows, units, props):
    """Identifiers in row-major order, matching the forecast matrices."""
    data = rows.to_frame(index=False).merge(units.to_frame(index=False), how="cross")
    data["task_type"] = data.dataset_id.map(props.task_type)
    return data


def _targets(frame, props, columns):
    if (frame.empty or frame[columns].isna().any().any() or not frame.folds.eq(5).all()
            or not frame.task_type.eq(frame.dataset_id.map(props.task_type)).all()):
        raise ValueError("Expected complete, task-matched five-fold B6 measurements")
    if not np.isfinite(frame[columns].to_numpy(float)).all():
        raise ValueError("Invalid B6 targets")


def _dataset_tables(gains, props, alpha):
    rows = gains[gains.representation.str.match(r"^decision/(joint|both)/[^/]+$", na=False)].copy()
    _targets(rows, props, ["headroom_share", "raw_gain", "headroom"])
    if (not rows.headroom.gt(0).all() or not np.allclose(
            rows.raw_gain, rows.headroom_share * rows.headroom, atol=1e-12, rtol=1e-8)):
        raise ValueError("Dataset forecasts require consistent, positive baseline gaps")
    rows[["view", "provider"]] = rows.representation.str.split("/", expand=True)[[1, 2]]
    pairs = pd.MultiIndex.from_product(
        [sorted(rows.model_id.unique()), sorted(rows.provider.unique())], names=_PAIR)
    units = pd.MultiIndex.from_product(
        [*pairs.levels, ["joint", "both"]], names=[*_PAIR, "view"])
    index = ["dataset_id", *units.names]
    if rows[index].isna().any().any() or rows.duplicated(index).any():
        raise ValueError("Invalid dataset gain identity")
    table = rows.set_index(index)[["headroom_share", "raw_gain"]].unstack(units.names)
    y = table.headroom_share.reindex(index=props.index, columns=units).to_numpy(float)
    if not np.isfinite(y).all() or len(rows) != y.size:
        raise ValueError("Incomplete decision model × predictor × dataset × view grid")
    raw = table.raw_gain.reindex(index=props.index, columns=units).to_numpy(float)
    x = np.column_stack((_design(props), np.log10(props.n_text_fields),
                         props.task_type.map(task_family).eq("regression")))
    grid = _grid(props.index, units, props)
    predictions, scores = [], []
    families = props.task_type.map(task_family).to_numpy()
    for strategy, predicted, accuracy, counts, within, matched in _dataset_predictions(x, y, families, alpha):
        predictions.append(grid.assign(strategy=strategy, actual=y.ravel(), predicted=predicted.ravel(),
                                       raw_gain=raw.ravel()))
        scores.append(grid.assign(strategy=strategy, absolute_error=np.abs(y - predicted).ravel(),
                                  pair_accuracy=accuracy.ravel(), n_pairs=counts.ravel(),
                                  within_family_accuracy=within.ravel(), within_family_pairs=matched.ravel()))
    return pairs, pd.concat(predictions, ignore_index=True), pd.concat(scores, ignore_index=True)


def _column_tables(importance, props, pairs, profiles, alpha):
    multiple = props[props.n_text_fields.gt(1)]
    if len(multiple) < 4:
        raise ValueError("Column transfer needs at least four multi-field datasets")
    _targets(importance, multiple, ["importance"])
    fields = pd.MultiIndex.from_tuples(
        [(d, j) for d, n in multiple.n_text_fields.items() for j in range(int(n))], names=_FIELD)
    if profiles is None:
        profiles = _field_profiles(multiple)
    if (profiles.empty or profiles.duplicated(_FIELD).any() or len(profiles) != len(fields)
            or profiles.duplicated(["dataset_id", "column_name"]).any()):
        raise ValueError("Expected one descriptor per measured text field")
    profiles = profiles.set_index(_FIELD).reindex(fields)
    if profiles.column_name.isna().any():
        raise ValueError("Text column identity differs from B6")
    keys = [*_FIELD, *_PAIR]
    if importance[keys].isna().any().any() or importance.duplicated(keys).any():
        raise ValueError("Invalid column refit identity")
    table = importance.pivot(index=_FIELD, columns=_PAIR, values="importance")
    table = table.reindex(index=fields, columns=pairs)
    if table.isna().any().any() or len(importance) != table.size:
        raise ValueError("Incomplete single-column omission grid")

    # The target is relative importance within one table. Its rank is comparable
    # across different task metrics and cannot be dominated by a single R² outlier.
    unit = fields.get_level_values("dataset_id")
    sizes = multiple.n_text_fields.loc[unit].to_numpy(float)
    ranks = table.groupby(level="dataset_id").rank(method="average").to_numpy(float)
    target = (ranks - 1) / (sizes[:, None] - 1)
    descriptors = _design(profiles)
    centered = descriptors - profiles[_TEXT].groupby(level="dataset_id").transform("mean").to_numpy()
    grid = _grid(fields, pairs, props)
    grid["column_name"] = np.repeat(profiles.column_name.to_numpy(), len(pairs))
    actual = table.to_numpy(float)
    predicted = np.empty_like(actual)
    for key in multiple.index:
        held = unit == key
        predicted[held] = _ridge(centered, target, ~held, 1 / sizes, alpha)
    predictions, scores = [], []
    for strategy, priority in [("ridge", predicted), ("shortest", descriptors[:, :1]),
                               ("random", np.zeros_like(actual))]:
        priority = np.broadcast_to(priority, actual.shape)
        predictions.append(grid.assign(strategy=strategy, importance=actual.ravel(),
                                       priority=priority.ravel()))
        for key in multiple.index:
            gain, order = actual[unit == key], priority[unit == key]
            # Uniform choice among tied minima. All fields tie for the random rule.
            chosen = order == order.min(axis=0)
            loss = (chosen * gain).sum(axis=0) / chosen.sum(axis=0)
            left, right = np.triu_indices(len(gain), k=1)
            accuracy = _scores(gain[left] - gain[right], order[left] - order[right])
            counts = np.isfinite(accuracy).sum(axis=0)
            scores.append(pairs.to_frame(index=False).assign(
                dataset_id=key, task_type=multiple.at[key, "task_type"], strategy=strategy,
                loss=loss, regret=loss - gain.min(axis=0),
                pair_accuracy=_accuracy(np.nansum(accuracy, axis=0), counts), n_pairs=counts,
            ))
    return pd.concat(predictions, ignore_index=True), pd.concat(scores, ignore_index=True)


def acquisition_levels(b6_frames, *, field_profiles=None, alpha=1.0):
    """Forecast table gains and single-field omission losses from a verified B6 export.

    Average evaluation records within dataset first. Report raw omission loss
    separately for classification and regression. Pair accuracies are descriptive,
    as held-out pairs overlap. An invalid or incomplete panel fails explicitly.
    """
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Ridge penalty must be positive")
    props = b6_frames["properties"].set_index("dataset_id", verify_integrity=True).sort_index()
    if (len(props) < 5 or props.index.hasnans or props.task_type.isna().any()
            or not props.n_text_fields.ge(1).all() or not props.n_text_fields.mod(1).eq(0).all()):
        raise ValueError("Expected at least five datasets with valid text-field counts")
    pairs, forecasts, errors = _dataset_tables(b6_frames["dataset_gains"], props, alpha)
    column, omission = _column_tables(b6_frames["column_importance"], props, pairs,
                                      field_profiles, alpha)
    return dict(zip(LEVEL_TABLES, (forecasts, errors, column, omission), strict=True))
