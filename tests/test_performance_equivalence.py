"""Speed-ups that must reproduce the previous implementation exactly (old path vs new path)."""

import datetime
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from decisionlift.core.utils.serialization import canonical_json, scalar
from decisionlift.evaluations.common import label_probe
from decisionlift.evaluations.common.predictors import FoldInput, _typed_json

# ----------------------------------------------------------------- FoldInput typed JSON


class _OldFoldInput(FoldInput):
    """FoldInput before the per-value memo: one `canonical_json(scalar(v))` per cell."""

    def fit(self, x):
        super().fit(x)
        self.vocabulary_ = {
            c: {v: i for i, v in enumerate(sorted({canonical_json(scalar(v)) for v in x[c].dropna()}))}
            for c in self.categorical_
        }
        return self

    def transform(self, x, *, strings=False, categories=False):
        out = super().transform(x)  # numeric columns are unchanged
        for c in self.categorical_:
            if strings:
                out[c] = x[c].map(lambda v: canonical_json(scalar(v)))
            elif categories:
                vocabulary = list(self.vocabulary_[c])
                values = x[c].map(lambda v: None if pd.isna(v) else canonical_json(scalar(v)))
                out[c] = pd.Categorical(values.where(values.isin(vocabulary)), categories=vocabulary)
            else:
                out[c] = x[c].map(
                    lambda v, column=c: self.vocabulary_[column].get(canonical_json(scalar(v)), np.nan)
                ).astype(float)
        return out


def _mixed_frame(n, seed):
    rng = np.random.default_rng(seed)
    # Values whose typed JSON differs although they compare (or hash) equal: 1/1.0/True,
    # 0.0/-0.0/False, "1"/1, and missing markers of several kinds.
    pool = np.array(["a", "b", "", "Ünïcode", "1", 1, 1.0, True, 0, 0.0, -0.0, False, None, np.nan,
                     pd.NA, np.int64(1), np.float64(-0.0), np.bool_(True), np.str_("a"),
                     2**70, datetime.date(2026, 1, 2), pd.Timestamp("2026-01-02")], dtype=object)
    return pd.DataFrame({
        "mixed": pool[rng.integers(0, len(pool), n)],
        "strings": np.array(["x", "y", "z", None], dtype=object)[rng.integers(0, 4, n)],
        "booleans": np.array([True, False, None], dtype=object)[rng.integers(0, 3, n)],
        "category": pd.Categorical(np.array(["p", "q", None], dtype=object)[rng.integers(0, 3, n)]),
        "string_dtype": pd.array(np.array(["s", "t", None], dtype=object)[rng.integers(0, 3, n)],
                                 dtype="string"),
        "number": rng.normal(size=n),
    })


def test_fold_input_memoised_typed_json_matches_per_cell_conversion():
    train, test = _mixed_frame(3000, 0), _mixed_frame(1000, 1)
    new, old = FoldInput().fit(train), _OldFoldInput().fit(train)
    assert new.vocabulary_ == old.vocabulary_
    for kwargs in ({}, {"strings": True}, {"categories": True}):
        for frame in (train, test):
            pd.testing.assert_frame_equal(new.transform(frame, **kwargs), old.transform(frame, **kwargs),
                                          check_exact=True)


def test_typed_json_memo_keeps_equal_but_distinct_values_apart():
    convert = _typed_json()
    values = ["1", 1, True, 1.0, 0, False, 0.0, -0.0, None, np.nan, np.int64(1), 2**70, "a", "a"]
    assert [convert(v) for v in values * 2] == [canonical_json(scalar(v)) for v in values * 2]
    missing = _typed_json(missing_as_none=True)
    assert [missing(v) for v in values] == [None if pd.isna(v) else canonical_json(scalar(v)) for v in values]


# ----------------------------------------------------------------- supervised probe


def _old_fit(x, labels, n_outputs, c, seed, convergence=None):
    if len(np.unique(labels)) < 2:
        return label_probe._Prior(labels, n_outputs)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = label_probe._pipeline(c, seed).fit(x, labels)
    if convergence is not None:
        convergence["fits"] += 1
        convergence["max_iterations"] = max(
            convergence["max_iterations"], int(np.max(model.named_steps["logisticregression"].n_iter_)))
    return model


def _old_choose_c(self, matrix, labels, targets, stream, convergence):
    """`SupervisedProbe._choose_c` before preprocessing reuse (C-major, full pipeline per fit)."""
    losses = {}
    regression = self.task_type == "regression"
    inner = (label_probe.KFold(self.inner_folds, shuffle=True, random_state=stream) if regression
             else label_probe._splitter(labels, self.inner_folds, stream))
    partitions = []
    for a, t in inner.split(matrix, labels):
        if regression:
            edges = label_probe.regression_bins(targets[a])
            fit_labels = label_probe.encode_target(targets[a], self.task_type, self.classes, edges)
            validation_labels = label_probe.encode_target(targets[t], self.task_type, self.classes, edges)
        else:
            fit_labels, validation_labels = labels[a], labels[t]
        partitions.append((a, t, fit_labels, validation_labels))
    for c in self.c_grid:
        scores = []
        for a, t, fit_labels, validation_labels in partitions:
            model = _old_fit(matrix[a], fit_labels, self.n_outputs, c, self.seed, convergence)
            scores.append(label_probe._log_loss(validation_labels,
                                                label_probe._predict(model, matrix[t], self.n_outputs)))
        losses[c] = float(np.mean(scores))
    return min(self.c_grid, key=lambda c: (losses[c], c)), losses


def _embeddings(n, groups, dim, seed, missing=0.1):
    """Anisotropic, correlated 'embedding' blocks with whole-vector missingness."""
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n, 6))
    columns, data = [], []
    for g in range(groups):
        mixing = rng.normal(size=(6, dim)) * np.linspace(3, 0.1, dim)
        block = latent @ mixing + 0.5 * rng.normal(size=(n, dim)) + 2.0
        block[rng.random(n) < missing] = np.nan
        data.append(block)
        columns.append([f"frozen_e5__text_{g:03d}__{j:03d}" for j in range(dim)])
    x = pd.DataFrame(np.hstack(data), index=[f"csv:{i}" for i in range(n)],
                     columns=[c for group in columns for c in group])
    return x, columns, latent


def _targets(task, latent, seed):
    rng = np.random.default_rng(seed)
    score = latent[:, 0] + 0.5 * latent[:, 1] + rng.normal(scale=0.7, size=len(latent))
    if task == "regression":
        return pd.Series(score), []
    if task == "binary_classification":
        return pd.Series(score > 0), [False, True]
    classes = ["w", "x", "y", "z"]
    return pd.Series(np.array(classes, dtype=object)[np.digitize(score, [-1, 0, 1])]), classes


def _probe_run(x, y, groups, view, task, classes):
    probe = label_probe.SupervisedProbe(groups, view=view, task_type=task, classes=classes, seed=7)
    train, rest = x.iloc[:150], x.iloc[150:]
    table = probe.fit_transform(train, y.iloc[:150])
    return table, probe.transform(rest), probe.diagnostics_


@pytest.mark.parametrize("task", ["binary_classification", "multiclass_classification", "regression"])
def test_probe_preprocessing_reuse_matches_full_pipeline_per_fit(task, monkeypatch):
    x, groups, latent = _embeddings(200, 2, 12, seed=3)
    y, classes = _targets(task, latent, seed=4)
    label_probe._BLOCK_MEMO.clear()
    new = _probe_run(x, y, groups, "per_column", task, classes)
    monkeypatch.setattr(label_probe.SupervisedProbe, "_choose_c", _old_choose_c)
    label_probe._BLOCK_MEMO.clear()
    old = _probe_run(x, y, groups, "per_column", task, classes)
    for a, b in zip(new[:2], old[:2]):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        assert np.nanmax(np.abs(a.to_numpy() - b.to_numpy())) == 0
    assert new[2] == old[2]


def test_prepared_fit_is_bit_identical_to_pipeline_fit():
    x, groups, latent = _embeddings(300, 1, 32, seed=5, missing=0)
    x.iloc[::7, 3] = np.nan  # exercise the imputer
    matrix = x.to_numpy()
    target, classes = _targets("multiclass_classification", latent, 6)
    labels = label_probe.encode_target(target, "multiclass_classification", classes)
    prepared = label_probe._prepare(matrix[:200], 7)
    validation = prepared[0].transform(matrix[200:])
    for c in label_probe.C_GRID:
        old = _old_fit(matrix[:200], labels[:200], 4, c, 7)
        new = label_probe._fit(None, labels[:200], 4, c, 7, prepared=prepared)
        lr_old, lr_new = old.named_steps["logisticregression"], new.named_steps["logisticregression"]
        assert np.array_equal(lr_old.coef_, lr_new.coef_) and np.array_equal(lr_old.intercept_, lr_new.intercept_)
        assert np.array_equal(lr_old.n_iter_, lr_new.n_iter_)
        assert np.array_equal(label_probe._predict(old, matrix[200:], 4),
                              label_probe._predict(new, validation, 4, transformed=True))
        assert np.array_equal(label_probe._predict(old, matrix[200:], 4),
                              label_probe._predict(new, matrix[200:], 4))


@pytest.mark.parametrize("task", ["binary_classification", "regression"])
def test_single_text_joint_view_reuses_identical_per_column_block(task, monkeypatch):
    x, groups, latent = _embeddings(200, 1, 10, seed=8)
    y, classes = _targets(task, latent, seed=9)
    label_probe._BLOCK_MEMO.clear()
    fresh = _probe_run(x, y, groups, "joint", task, classes)
    label_probe._BLOCK_MEMO.clear()
    _probe_run(x, y, groups, "per_column", task, classes)
    fits = []
    original = label_probe._fit
    monkeypatch.setattr(label_probe, "_fit", lambda *a, **k: fits.append(1) or original(*a, **k))
    reused = _probe_run(x, y, groups, "joint", task, classes)
    assert not fits  # the joint block was not refitted
    for a, b in zip(reused[:2], fresh[:2]):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert reused[2] == fresh[2] and list(reused[2][0]) == list(fresh[2][0])  # same key order


def test_multi_text_joint_view_is_not_taken_from_the_memo():
    x, groups, latent = _embeddings(200, 2, 6, seed=10)
    y, classes = _targets("binary_classification", latent, seed=11)
    label_probe._BLOCK_MEMO.clear()
    _probe_run(x, y, groups, "per_column", "binary_classification", classes)
    joint = _probe_run(x, y, groups, "joint", "binary_classification", classes)
    label_probe._BLOCK_MEMO.clear()
    fresh = _probe_run(x, y, groups, "joint", "binary_classification", classes)
    pd.testing.assert_frame_equal(joint[0], fresh[0], check_exact=True)
    assert joint[2] == fresh[2]
