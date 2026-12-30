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


def test_fold_input_builds_wide_folds_once_without_changing_values_or_source():
    index = pd.Index([2, 8, 2, 5], name="row")
    columns = {f"x{i}": [float(i), -np.inf, np.inf, np.nan] for i in range(120)}
    data = pd.DataFrame({
        **columns,
        "flag": pd.array([True, False, None, False], dtype="boolean"),
        "count": pd.array([None, 2, 7, 0], dtype="Int64"),
        "time": pd.to_datetime(["1970-01-01", None, "1970-01-03", "1969-12-31"], utc=True),
    }, index=index)
    original = data.copy(deep=True)
    expected = pd.DataFrame({
        **{f"x{i}": [float(i), np.nan, np.nan, np.nan] for i in range(120)},
        "flag": [1., 0., np.nan, 0.],
        "count": [np.nan, 2., 7., 0.],
        "time": [0., np.nan, 172800., -86400.],
    }, index=index)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        transformed = FoldInput().fit(data).transform(data)
    pd.testing.assert_frame_equal(data, original, check_exact=True)
    pd.testing.assert_frame_equal(transformed, expected, check_exact=True)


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


# ----------------------------------------------------------------- parallel probe views


def _stored(cache):
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(cache)) as db:
        return sorted(db.execute("SELECT key, sha256 FROM features").fetchall())


@pytest.mark.parametrize("task", ["multiclass_classification", "regression"])
def test_parallel_views_store_bit_identical_probe_features(task, tmp_path):
    x, groups, latent = _embeddings(160, 2, 8, seed=12)
    y, classes = _targets(task, latent, seed=13)
    train = x.iloc[:120]
    options = dict(task_type=task, classes=classes, seed=7, embedding_artifacts=["fixture"], warm_start=False)
    stored = {}
    for processes in (1, 2):
        cache = tmp_path / f"probe_{processes}.sqlite3"
        tasks = [(train, y.iloc[:120], x, groups, view, {**options, "prepared_cache": cache})
                 for view in label_probe.VIEWS]
        label_probe._BLOCK_MEMO.clear()
        assert label_probe.run_views(label_probe.prepare_view, tasks, processes=processes,
                                     threads=1) == list(label_probe.VIEWS)
        stored[processes] = cache
    # Same keys and the same payload checksums (values, row/column order, diagnostics).
    assert _stored(stored[1]) == _stored(stored[2]) and len(_stored(stored[1])) == 2
    for view in label_probe.VIEWS:
        key = label_probe.identity(train.index, y.iloc[:120], groups, view, task, 7, ["fixture"],
                                   classes=classes, warm_start=False)
        serial, parallel = label_probe.read(stored[1], key), label_probe.read(stored[2], key)
        pd.testing.assert_frame_equal(serial[0], parallel[0], check_exact=True)
        assert serial[1] == parallel[1]


def test_view_plan_splits_the_allocation_and_keeps_fit_threads_fixed():
    two, one = [["a"], ["b"]], [["a"]]
    assert label_probe.view_plan(two, 8) == (2, 4)
    assert label_probe.view_plan(one, 8) == (1, 4)  # joint repeats per-column: one process, memo
    assert label_probe.view_plan(two, 1) == (1, 1)
    assert label_probe.view_plan(two, 5) == (2, 2)


def test_allocated_cpus_comes_from_the_platform(monkeypatch):
    from decisionlift.core import platform
    from decisionlift.platform import slurm

    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    assert slurm.allocated_cpus() == 8
    monkeypatch.delenv("SLURM_CPUS_PER_TASK")
    assert slurm.allocated_cpus() is None
    assert platform.allocated_cpus() >= 1


# ----------------------------------------------------------------- warm-start option


def test_warm_start_is_off_and_leaves_every_v5_identity_unchanged(tmp_path):
    from decisionlift.core.utils.serialization import digest
    from decisionlift.evaluations.common import acceptance

    assert label_probe.warm_start_setting() is False
    assert label_probe.probe_version() == label_probe.VERSION == "supervised-probe-v5"
    assert label_probe.cache_path("D", "e").parent.parent.name == label_probe.VERSION
    args = (pd.Index(["csv:0", "csv:1"]), pd.Series([0, 1]), [["a"]], "joint", "binary_classification", 1, ["x"])
    off = label_probe.identity(*args, classes=[0, 1])
    assert off == label_probe.identity(*args, classes=[0, 1], warm_start=False)
    import sklearn

    from decisionlift.core.provenance import versions

    v5 = digest({  # the identity body before the option existed
        "version": "supervised-probe-v5", "sklearn": sklearn.__version__, "implementation": versions("B3"),
        "training_rows": ["csv:0", "csv:1"], "targets_sha256": digest([canonical_json(scalar(v)) for v in [0, 1]]),
        "columns": [["a"]], "view": "joint", "task_type": "binary_classification", "seed": 1,
        "class_order": [0, 1], "c_grid": list(label_probe.C_GRID), "inner_folds": label_probe.INNER_FOLDS,
        "crossfit_folds": label_probe.CROSSFIT_FOLDS,
        "solver": {"name": "lbfgs", "max_iter": label_probe.MAX_ITER, "tol": label_probe.SOLVER_TOL,
                   "require_convergence": True},
        "embedding_artifacts": ["x"],
    })
    assert off == v5
    on = label_probe.identity(*args, classes=[0, 1], warm_start=True)
    assert on != off
    assert label_probe.probe_version(True) == label_probe.WARM_START_VERSION != label_probe.VERSION
    assert label_probe.cache_path("D", "e", warm_start=True) != label_probe.cache_path("D", "e")
    assert "supervised_probe" not in acceptance.evaluation_body()
    assert digest(acceptance.evaluation_body()) == acceptance.evaluation_identity()


def test_turning_warm_start_on_moves_the_evaluation_identity(monkeypatch):
    from decisionlift.evaluations.common import acceptance

    before = acceptance.evaluation_identity()
    original = acceptance.load_yaml
    monkeypatch.setattr(acceptance, "load_yaml", lambda name: {"warm_start_c_path": True}
                        if name == "B3/supervised_probe" else original(name))
    assert acceptance.evaluation_body()["supervised_probe"] == {"warm_start_c_path": True}
    assert acceptance.evaluation_identity() != before


@pytest.mark.parametrize("task", ["binary_classification", "multiclass_classification", "regression"])
def test_warm_start_path_gives_valid_close_probe_outputs(task):
    x, groups, latent = _embeddings(200, 2, 12, seed=14)
    y, classes = _targets(task, latent, seed=15)
    runs = {}
    for warm in (False, True):
        label_probe._BLOCK_MEMO.clear()
        probe = label_probe.SupervisedProbe(groups, view="per_column", task_type=task, classes=classes,
                                            seed=7, warm_start=warm)
        runs[warm] = (probe.fit_transform(x.iloc[:150], y.iloc[:150]), probe.transform(x.iloc[150:]),
                      probe.diagnostics_)
    for cold, warm in zip(runs[False][:2], runs[True][:2]):
        assert list(cold.columns) == list(warm.columns)
        assert np.array_equal(np.isnan(cold.to_numpy()), np.isnan(warm.to_numpy()))
        assert np.nanmax(np.abs(cold.to_numpy() - warm.to_numpy())) < 0.05
    for cold, warm in zip(runs[False][2], runs[True][2]):
        assert set(cold["inner_log_loss"]) == set(warm["inner_log_loss"])
        assert warm["convergence"]["fits"] == cold["convergence"]["fits"]
