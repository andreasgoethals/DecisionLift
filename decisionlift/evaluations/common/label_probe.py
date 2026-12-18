"""B3 label-trained classifier on frozen embeddings ("supervised probe"), cross-fitted.

For one encoder and one view (each text column separately, or all text columns jointly) an
L2-regularised logistic regression is trained on the full standardized frozen embedding to
predict the target. Its output width equals the decision features: binary one probability
(the canonical-last positive class), multiclass C probabilities, regression nine
probabilities over equal-frequency target bins defined on the training rows.

Everything uses training rows only:

* inner CV selects regularisation strength by log loss, with stratification when feasible
  for classification and training-only quantiles in each regression split;
* each training row receives the prediction of a model fitted on the other four of five
  cross-fitting parts (unstratified, so neither the model nor the partition depends on the
  row's own label); that model's regression bin edges and C use only its own four parts;
* every other row receives the prediction of one model fitted on all training rows (bins and
  C from the training rows with text for that block).

Missing text stays missing (all probe outputs NaN for that block); the joint view imputes an
absent column with its training mean when at least one text column of the row is present.
Blocks too small for cross-fitting receive a fixed uniform distribution on present text.
Within a cross-fit part with a single training class, its training prior is sufficient.

Full-size arms read features prepared once per dataset/encoder/outer fold on a CPU allocation
(`python -m decisionlift.evaluations.common.label_probe --dataset D --encoder E`); B5 small-sample arms fit the
probe inline on the sampled rows. Numeric arrays only, no pickle.

Preparation fits the two views of an outer fold (per-column blocks; the joint block) in two
processes that split the allocated CPUs between their BLAS pools. Every fit uses the same
thread count whether the views run in parallel or one after the other; with one text column
they run one after the other, since the joint block then repeats the per-column block.

`config/B/B3.yaml` section `supervised_probe` holds `warm_start_c_path` (default off): warm
starts along the inner-CV C path change the outputs slightly and select their own probe version.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import logging
import sqlite3
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from decisionlift.core import platform as _platform
from decisionlift.core.utils.serialization import canonical_json, digest, scalar
from decisionlift.evaluations.common.cache_lock import transaction_lock

VERSION = "supervised-probe-v5"
#: Probe version with warm starts along the inner-CV C path (`warm_start_c_path: true`).
WARM_START_VERSION = "supervised-probe-v6-warm-start"
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
INNER_FOLDS = 3
CROSSFIT_FOLDS = 5
REGRESSION_BINS = 9
MAX_ITER = 10000  # L-BFGS stops earlier when it meets the convergence criterion.
SOLVER_TOL = 1e-4
VIEWS = ("per_column", "joint")
# The last fitted block, keyed by every input its computation reads. With one text column the
# joint block repeats the per-column block exactly (same rows, matrix, labels and stream), so
# preparing both views in one process fits it once. Holds probabilities and one model only.
_BLOCK_MEMO = {}


def warm_start_setting():
    """`warm_start_c_path` of the `B3/supervised_probe` configuration (a boolean, default off)."""
    from decisionlift.core.utils.config import load_yaml

    value = load_yaml("B3/supervised_probe").get("warm_start_c_path", False)
    if type(value) is not bool:
        raise ValueError("B3/supervised_probe warm_start_c_path must be true or false")
    return value


def _warm(warm_start):
    return warm_start_setting() if warm_start is None else bool(warm_start)


def probe_version(warm_start=None):
    """The probe version: v5 without warm starts, its own version with them."""
    return WARM_START_VERSION if _warm(warm_start) else VERSION


def output_width(task_type, classes):
    if task_type == "binary_classification":
        return 1
    if task_type == "regression":
        return REGRESSION_BINS
    return len(classes)


def regression_bins(y_train):
    """Equal-frequency cut points of the training targets (8 interior quantiles)."""
    y = np.asarray(y_train, dtype=float)
    return np.quantile(y, np.arange(1, REGRESSION_BINS) / REGRESSION_BINS)


def encode_target(y, task_type, classes, edges=None):
    if task_type == "regression":
        return np.searchsorted(edges, np.asarray(y, dtype=float), side="right")
    mapping = {canonical_json(c): i for i, c in enumerate(classes)}
    return np.array([mapping[canonical_json(scalar(v))] for v in y])


def _splitter(labels, folds, seed):
    counts = np.bincount(labels)
    if counts[counts > 0].min() >= folds:
        return StratifiedKFold(folds, shuffle=True, random_state=seed)
    return KFold(folds, shuffle=True, random_state=seed)


def _pipeline(c, seed):
    return make_pipeline(
        SimpleImputer(strategy="mean", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, solver="lbfgs", tol=SOLVER_TOL, max_iter=MAX_ITER, random_state=seed),
    )


class _Prior:
    """Training class frequencies for a partition that cannot support a classifier."""

    def __init__(self, labels, n_outputs):
        counts = np.bincount(labels, minlength=n_outputs).astype(float)
        self.p = counts / counts.sum()

    def predict(self, x):
        return np.tile(self.p, (len(x), 1))


def _prepare(x, seed):
    """The pipeline's imputer and scaler fitted on `x`, with `x` transformed exactly as
    `Pipeline.fit` passes it to the classifier. Both steps are independent of C."""
    steps = _pipeline(C_GRID[0], seed)[:-1]
    return steps, steps.fit_transform(x)


def _fit(x, labels, n_outputs, c, seed, convergence=None, prepared=None, previous=None):
    """`prepared` (from `_prepare` on these rows) reuses the C-independent preprocessing
    across a C grid; the classifier then receives the identical transformed matrix.

    `previous`: the model fitted on the same prepared rows at the preceding (smaller) C of the
    grid. Its classifier is refitted in place at `c`, starting from its coefficients."""
    if len(np.unique(labels)) < 2:
        return _Prior(labels, n_outputs)
    started = time.monotonic()
    if prepared is not None:
        x = prepared[1]
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            if prepared is None:
                model = _pipeline(c, seed).fit(x, labels)
            elif previous is not None:
                model = previous
                model[-1].set_params(C=c, warm_start=True)
                model[-1].fit(x, labels)
            else:
                model = _pipeline(c, seed)
                model.steps[:-1] = prepared[0].steps
                model[-1].fit(x, labels)
        except ConvergenceWarning as exc:
            raise RuntimeError(
                f"Supervised probe failed to converge (C={c}, {len(labels)} training rows, "
                f"{x.shape[1]} features, limit {MAX_ITER}): {exc}"
            ) from exc
    iterations = int(np.max(model.named_steps["logisticregression"].n_iter_))
    logging.getLogger(__name__).info("fit rows=%d columns=%d C=%g iterations=%d elapsed_s=%.2f",
                                     len(labels), x.shape[1], c, iterations, time.monotonic() - started)
    if convergence is not None:
        convergence["fits"] += 1
        convergence["max_iterations"] = max(convergence["max_iterations"], iterations)
    return model


def _predict(model, x, n_outputs, *, transformed=False):
    """`transformed`: `x` already passed through the model's fitted imputer and scaler."""
    if isinstance(model, _Prior):
        return model.predict(x)
    full = np.zeros((len(x), n_outputs))
    full[:, model.classes_] = (model[-1] if transformed else model).predict_proba(x)
    return full


def _log_loss(labels, p):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(labels)), labels], 1e-15, 1))))


class SupervisedProbe:
    """Cross-fitted training features and a full-training model for every other row."""

    def __init__(self, groups, *, view, task_type, classes, seed, c_grid=C_GRID,
                 inner_folds=INNER_FOLDS, crossfit_folds=CROSSFIT_FOLDS, warm_start=False):
        if view not in VIEWS:
            raise ValueError("Unknown probe view")
        self.groups = [list(g) for g in groups]
        self.view, self.task_type, self.classes = view, task_type, list(classes)
        self.seed, self.c_grid = seed, tuple(c_grid)
        self.inner_folds, self.crossfit_folds = inner_folds, crossfit_folds
        self.warm_start = bool(warm_start)
        self.n_outputs = REGRESSION_BINS if task_type == "regression" else len(self.classes)

    def _blocks(self):
        if self.view == "per_column":
            return [(f"text_{i:03d}", group) for i, group in enumerate(self.groups)]
        return [("all_text", [c for g in self.groups for c in g])]

    def _present(self, x, columns):
        finite = np.isfinite(x[columns].to_numpy(dtype=float))
        return finite.any(axis=1) if self.view == "joint" else finite.all(axis=1)

    def _output(self, name, p):
        if self.task_type == "binary_classification":
            p = p[:, -1:]
        return {f"probe__{name}__p_{j:02d}": p[:, j] for j in range(p.shape[1])}

    def _choose_c(self, matrix, labels, targets, stream, convergence):
        """C with the lowest mean inner log loss on these rows; a tie keeps the stronger
        regularisation. With warm starts each inner partition fits the C grid in ascending
        order, each fit starting from the previous C's coefficients."""
        losses = {}
        regression = self.task_type == "regression"
        inner = (KFold(self.inner_folds, shuffle=True, random_state=stream) if regression
                 else _splitter(labels, self.inner_folds, stream))
        partitions = []
        for a, t in inner.split(matrix, labels):
            if regression:
                edges = regression_bins(targets[a])
                fit_labels = encode_target(targets[a], self.task_type, self.classes, edges)
                validation_labels = encode_target(targets[t], self.task_type, self.classes, edges)
            else:
                fit_labels, validation_labels = labels[a], labels[t]
            partitions.append((a, t, fit_labels, validation_labels))
        # Partition-major order: the C-independent imputer/scaler of each inner partition is
        # fitted once and reused for every C (identical classifier inputs and scores).
        scores = {c: [] for c in self.c_grid}
        path = sorted(self.c_grid) if self.warm_start else self.c_grid
        for a, t, fit_labels, validation_labels in partitions:
            prepared = validation = previous = None
            if len(np.unique(fit_labels)) >= 2:
                prepared = _prepare(matrix[a], self.seed)
                validation = prepared[0].transform(matrix[t])
            for c in path:
                model = _fit(matrix[a] if prepared is None else None, fit_labels, self.n_outputs, c,
                             self.seed, convergence, prepared=prepared, previous=previous)
                if self.warm_start and prepared is not None:
                    previous = model
                predicted = (_predict(model, matrix[t], self.n_outputs) if prepared is None
                             else _predict(model, validation, self.n_outputs, transformed=True))
                scores[c].append(_log_loss(validation_labels, predicted))
        for c in self.c_grid:
            losses[c] = float(np.mean(scores[c]))
        return min(self.c_grid, key=lambda c: (losses[c], c)), losses

    def _block_key(self, matrix, present, targets, stream):
        """Digest of everything a fitted block depends on (not its name or row labels)."""
        if self.task_type == "regression":
            target_values = np.asarray(targets, dtype=float)
        else:
            target_values = np.asarray(encode_target(targets, self.task_type, self.classes), dtype=np.int64)
        h = hashlib.sha256()
        h.update(canonical_json({
            "shape": list(matrix.shape), "dtype": str(matrix.dtype), "stream": stream,
            "seed": self.seed, "task_type": self.task_type, "n_outputs": self.n_outputs,
            "classes": [canonical_json(scalar(c)) for c in self.classes], "c_grid": list(self.c_grid),
            "inner_folds": self.inner_folds, "crossfit_folds": self.crossfit_folds,
            "regression_bins": REGRESSION_BINS, "max_iter": MAX_ITER, "tol": SOLVER_TOL,
            "warm_start": self.warm_start,
        }).encode("utf-8"))
        for array in (present, target_values, matrix):
            h.update(np.ascontiguousarray(array).tobytes())
        return h.hexdigest()

    def fit_transform(self, x, y, *, block_index=None):
        """Cross-fitted features for the training rows; keeps full-training models."""
        self.models_, self.diagnostics_, self.fitted_blocks_ = [], [], []
        out = {}
        for b, (name, columns) in enumerate(self._blocks()):
            if block_index is not None and b != block_index:
                continue
            self.fitted_blocks_.append((name, columns))
            present = self._present(x, columns)
            matrix = x.loc[present, columns].to_numpy(dtype=float)
            targets = np.asarray(y, dtype=object)[present]
            values = np.full((len(x), self.n_outputs), np.nan)
            n = len(targets)
            convergence = {"fits": 0, "max_iterations": 0, "iteration_limit": MAX_ITER}
            diagnostic = {"block": name, "training_rows": int(n), "fallback": None, "convergence": convergence}
            if n < max(self.crossfit_folds, self.inner_folds) * 2:
                model = _Prior(np.arange(self.n_outputs), self.n_outputs) if n else None
                diagnostic["fallback"] = "uniform_label_independent" if n else "no_training_text"
                if n:
                    values[present] = model.predict(matrix)
                self.models_.append(model)
                diagnostic["selected_C"] = None
            elif (reused := _BLOCK_MEMO.get(
                    key := self._block_key(matrix, present, targets, self.seed + 7919 * b))) is not None:
                crossfit, model, evidence = reused
                logging.getLogger(__name__).info("block %s repeats the previous fitted block", name)
                values[present] = crossfit
                self.models_.append(model)
                diagnostic = copy.deepcopy(evidence)
                diagnostic["block"] = name
            else:
                stream = self.seed + 7919 * b
                edges = regression_bins(targets) if self.task_type == "regression" else None
                labels = encode_target(targets, self.task_type, self.classes, edges)
                if edges is not None:
                    diagnostic["regression_bin_edges"] = edges.tolist()
                chosen, losses = self._choose_c(matrix, labels, targets, stream, convergence)
                crossfit = np.full((n, self.n_outputs), np.nan)
                part_c = []
                # Unstratified parts: which rows share a part never depends on a row's own label.
                # Fully cross-fitted: each part's regression bins and C use only the rows that
                # part is trained on, never the rows it scores.
                parts = KFold(self.crossfit_folds, shuffle=True, random_state=stream + 1)
                for k, (a, t) in enumerate(parts.split(matrix)):
                    edges = regression_bins(targets[a]) if self.task_type == "regression" else None
                    part_labels = encode_target(targets[a], self.task_type, self.classes, edges)
                    if len(np.unique(part_labels)) < 2:
                        model, c = _Prior(part_labels, self.n_outputs), None
                    else:
                        c, _ = self._choose_c(matrix[a], part_labels, targets[a], stream + 101 * (k + 1), convergence)
                        model = _fit(matrix[a], part_labels, self.n_outputs, c, self.seed, convergence)
                    part_c.append(c)
                    crossfit[t] = _predict(model, matrix[t], self.n_outputs)
                values[present] = crossfit
                self.models_.append(_fit(matrix, labels, self.n_outputs, chosen, self.seed, convergence))
                diagnostic.update(selected_C=chosen, inner_log_loss={str(k): v for k, v in losses.items()},
                                  crossfit_selected_C=part_c)
                _BLOCK_MEMO.clear()
                _BLOCK_MEMO[key] = (crossfit, self.models_[-1], copy.deepcopy(diagnostic))
            self.diagnostics_.append(diagnostic)
            out.update(self._output(name, values))
        self.training_rows_ = set(x.index)
        return pd.DataFrame(out, index=x.index)

    def transform(self, x):
        """Full-training-model features for rows outside the training partition."""
        if set(x.index) & self.training_rows_:
            raise ValueError("Training rows receive cross-fitted probe features only")
        out = {}
        for (name, columns), model in zip(self.fitted_blocks_, self.models_, strict=True):
            present = self._present(x, columns)
            values = np.full((len(x), self.n_outputs), np.nan)
            if model is not None and present.any():
                values[present] = _predict(model, x.loc[present, columns].to_numpy(dtype=float),
                                           self.n_outputs)
            out.update(self._output(name, values))
        return pd.DataFrame(out, index=x.index)


def identity(train_index, y, groups, view, task_type, seed, artifacts, *, classes, warm_start=None):
    import sklearn

    from decisionlift.core.provenance import versions

    if not artifacts:
        raise ValueError("Probe reuse requires immutable embedding artifacts")
    warm = _warm(warm_start)
    # Without warm starts the body is exactly the v5 body, so stored v5 keys stay valid.
    options = {"warm_start_c_path": True} if warm else {}
    return digest({
        "version": probe_version(warm), **options,
        "sklearn": sklearn.__version__,
        "implementation": versions("B3"),
        "training_rows": list(train_index),
        "targets_sha256": digest([canonical_json(scalar(v)) for v in y]),
        "columns": groups, "view": view, "task_type": task_type, "seed": seed,
        "class_order": [scalar(label) for label in classes],
        "c_grid": list(C_GRID), "inner_folds": INNER_FOLDS, "crossfit_folds": CROSSFIT_FOLDS,
        "solver": {"name": "lbfgs", "max_iter": MAX_ITER, "tol": SOLVER_TOL, "require_convergence": True},
        "embedding_artifacts": artifacts,
    })


def cache_path(dataset_id, encoder, *, warm_start=None):
    from decisionlift.core.utils import paths

    return (paths.results_dir("supervised_probe", phase="B3") / probe_version(warm_start) / encoder
            / f"{dataset_id}.sqlite3")


def write(path, key, table, diagnostics, *, part=False, completed_parts=()):
    payload = io.BytesIO()
    np.savez_compressed(payload, rows=np.array(table.index, dtype=str),
                        columns=np.array(table.columns, dtype=str), values=table.to_numpy(float),
                        diagnostics=json.dumps(diagnostics))
    data = payload.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    with transaction_lock(path, write=True), closing(sqlite3.connect(path, timeout=120)) as db, db:
        db.execute("PRAGMA journal_mode=DELETE")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS features (key TEXT PRIMARY KEY, payload BLOB, sha256 TEXT)")
        relation = "partial_blocks" if part else "features"
        if part:
            db.execute("CREATE TABLE IF NOT EXISTS partial_blocks (key TEXT PRIMARY KEY, payload BLOB, sha256 TEXT)")
            if db.execute("SELECT 1 FROM features WHERE key=?", (key.rsplit(":", 1)[0],)).fetchone():
                return
        checksum = hashlib.sha256(data).hexdigest()
        inserted = db.execute(f"INSERT INTO {relation} VALUES (?,?,?) ON CONFLICT(key) DO NOTHING",
                              (key, data, checksum))
        if not inserted.rowcount:
            existing, recorded = db.execute(
                f"SELECT payload, sha256 FROM {relation} WHERE key=?", (key,)
            ).fetchone()
            if recorded != checksum or hashlib.sha256(existing).hexdigest() != recorded:
                raise ValueError("Conflicting prepared probe features for the same partition")
        if completed_parts:
            db.executemany("DELETE FROM partial_blocks WHERE key=?", [(item,) for item in completed_parts])


def read(path, key, *, part=False):
    if not path.is_file():
        return None
    relation = "partial_blocks" if part else "features"
    with transaction_lock(path), closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=120)
    ) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (relation,)).fetchone():
            return None
        row = db.execute(f"SELECT payload, sha256 FROM {relation} WHERE key=?", (key,)).fetchone()
    if row is None:
        return None
    if hashlib.sha256(row[0]).hexdigest() != row[1]:
        raise ValueError("Corrupt prepared probe features")
    with np.load(io.BytesIO(row[0]), allow_pickle=False) as saved:
        table = pd.DataFrame(saved["values"], index=saved["rows"].tolist(), columns=saved["columns"].tolist())
        return table, json.loads(str(saved["diagnostics"]))


class ProbeControl:
    """Replace raw embedding columns by probe features, then fit the fixed predictor.

    With `prepared_cache`, features prepared on CPU for this exact training partition are read
    (training rows cross-fitted, other rows from the full-training model); otherwise the probe
    is fitted inline on the supplied training rows (B5 small samples).
    """

    def __init__(self, estimator, groups, *, view, task_type, classes, seed,
                 prepared_cache=None, embedding_artifacts=None, prepare=False, warm_start=None):
        self.estimator, self.groups = estimator, groups
        self.warm_start = _warm(warm_start)
        self.probe = SupervisedProbe(groups, view=view, task_type=task_type, classes=classes,
                                     seed=seed, warm_start=self.warm_start)
        self.prepared_cache, self.embedding_artifacts = prepared_cache, embedding_artifacts
        self.prepare = prepare
        self.view, self.task_type, self.seed = view, task_type, seed

    def _replace(self, x, probe):
        result = x.drop(columns=[c for g in self.groups for c in g])
        return result.join(probe.loc[x.index], validate="one_to_one")

    def fit(self, x, y, *, all_rows=None):
        self.schema = list(x.columns)
        self.table_ = None
        if self.prepared_cache is not None:
            key = identity(x.index, y, self.groups, self.view, self.task_type, self.seed,
                           self.embedding_artifacts, classes=self.probe.classes,
                           warm_start=self.warm_start)
            cached = read(self.prepared_cache, key)
            if cached is None:
                if not self.prepare:
                    raise ValueError("Missing CPU-prepared probe features; run decisionlift.evaluations.common.label_probe")
                rest = all_rows.drop(index=x.index)
                tables, diagnostics, parts = [], [], []
                for index, (name, _) in enumerate(self.probe._blocks()):
                    block_key = f"{key}:{index}"
                    saved = read(self.prepared_cache, block_key, part=True)
                    if saved is None:
                        logging.getLogger(__name__).info("starting probe block %s partition=%s", name, key)
                        train = self.probe.fit_transform(x, y, block_index=index)
                        block = pd.concat([train, self.probe.transform(rest)])
                        saved = block, self.probe.diagnostics_
                        write(self.prepared_cache, block_key, *saved, part=True)
                    block, evidence = saved
                    if (not block.index.equals(x.index.append(rest.index))
                            or len(evidence) != 1 or evidence[0]["block"] != name):
                        raise ValueError("Prepared probe block has different rows or field identity")
                    tables.append(block)
                    diagnostics.extend(evidence)
                    parts.append(block_key)
                write(self.prepared_cache, key, pd.concat(tables, axis=1), diagnostics, completed_parts=parts)
                return self
            if self.prepare:  # Resumed CPU preparation: this partition is already stored.
                return self
            self.table_, self.probe_diagnostics_ = cached
            training = self.table_.loc[x.index]
        else:
            training = self.probe.fit_transform(x, y)
            self.probe_diagnostics_ = self.probe.diagnostics_
        self.training_rows_ = set(x.index)
        transformed = self._replace(x, training)
        self.output_feature_count_ = transformed.shape[1]
        self.estimator.fit(transformed, y)
        if hasattr(self.estimator, "classes_"):
            self.classes_ = self.estimator.classes_
        return self

    def transform(self, x):
        if list(x.columns) != self.schema:
            raise ValueError("Probe control schema changed")
        if set(x.index) & self.training_rows_:
            raise ValueError("Probe features for training rows are cross-fitted at fit time only")
        probe = self.table_.loc[x.index] if self.table_ is not None else self.probe.transform(x)
        return self._replace(x, probe)

    def attribution_projection(self, x, groups):
        """Permute the actual held-out probe outputs the fitted predictor consumes."""
        frame = self.transform(x)
        projected = [g for g in groups if g["kind"] != "embedding"]
        embeddings = [g for g in groups if g["kind"] == "embedding"]
        for name, raw_columns in self.probe._blocks():
            members = [g for g in embeddings if set(raw_columns).intersection(g["columns"])]
            if not members:
                raise ValueError(f"No attribution group covers probe block {name}")
            shared = self.view == "joint"
            group = dict(members[0])
            group.update(group=f"probe__{name}", mode=self.view,
                         text_index=None if shared else group["text_index"],
                         text_field="all_text" if shared else group["text_field"],
                         columns=[c for g in members for c in g["columns"] if c in frame]
                                 + [c for c in frame if str(c).startswith(f"probe__{name}__")])
            projected.append(group)
        return frame, projected, self.estimator

    def close(self):
        close = getattr(self.estimator, "close", None)
        if callable(close):
            close()

    def predict(self, x):
        return self.estimator.predict(self.transform(x))

    def predict_proba(self, x):
        return self.estimator.predict_proba(self.transform(x))


def view_plan(groups, cpus):
    """`(processes, BLAS threads per fit)` for preparing both views of one outer fold.

    The two views are independent: each reads only the fold's training rows and embeddings and
    writes its own keys. Every fit gets half the allocation, whether the views run in
    parallel or not, so the plan never changes a fit's thread count. One text column: the joint
    block repeats the per-column block, so both views run in one process and it is fitted once.
    """
    threads = max(1, cpus // len(VIEWS))
    processes = len(VIEWS) if cpus >= len(VIEWS) and len(groups) > 1 else 1
    return processes, threads


def prepare_view(train, target, all_rows, groups, view, options):
    """Prepare and store one view of one outer-training partition (see `ProbeControl.fit`)."""
    ProbeControl(None, groups, view=view, prepare=True, **options).fit(train, target, all_rows=all_rows)
    return view


def _limited(arguments):
    function, args, threads, log_level = arguments
    from threadpoolctl import threadpool_limits

    if log_level <= logging.INFO and not logging.getLogger().handlers:
        logging.basicConfig(level=log_level, format="%(asctime)s %(message)s")
    with threadpool_limits(limits=threads):
        return function(*args)


def run_views(function, tasks, *, processes, threads):
    """`function(*args)` for each task (one per view) with `threads` BLAS threads per process.

    `processes > 1` runs the tasks in that many spawned processes (no fork of a process with
    live BLAS pools); results keep the task order. Each view writes only its own cache keys.
    """
    level = logging.getLogger().getEffectiveLevel()
    work = [(function, args, threads, level) for args in tasks]
    if processes <= 1 or len(work) <= 1:
        return [_limited(item) for item in work]
    import multiprocessing

    with ProcessPoolExecutor(max_workers=min(processes, len(work)),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(_limited, work))


def _fold_plan(dataset_id, number):
    """The outer fold's training embeddings/targets, all rows and probe options (no labels
    outside the fold's training rows enter a fit)."""
    from decisionlift.core.registry import load_catalog, load_dataset, selected_entries
    from decisionlift.core.utils.config import load_yaml
    from decisionlift.evaluations.common.protocol import shared_splits

    cfg = load_yaml("B3")
    entry = next((e for e in selected_entries(load_catalog(), cfg) if e["id"] == dataset_id), None)
    if entry is None:
        raise ValueError("Unselected dataset")
    dataset = load_dataset(entry, allow_download=False)
    split = shared_splits(dataset, seed=cfg["random_seed"], folds=5)
    if number is not None and (type(number) is not int or number not in range(len(split["folds"]))):
        raise ValueError("Invalid probe outer fold")
    return dataset, split["folds"], cfg["random_seed"]


def _fold_inputs(dataset, encoder, seed):
    from decisionlift.features.extraction.text_embeddings import encoder_config, load

    vectors = load(dataset, encoder_config(encoder))
    target = pd.Series(dataset.frame[dataset.metadata.target].to_numpy(), index=vectors.index)
    options = {"task_type": dataset.metadata.task_type, "classes": dataset.metadata.classes,
               "seed": seed, "embedding_artifacts": vectors.attrs["feature_artifact_ids"]}
    return vectors, target, options


def _prepare_stored_view(dataset_id, encoder, number, view, warm_start):
    """One view of one outer fold, read from the stores in this process (no frame transfer)."""
    dataset, folds, seed = _fold_plan(dataset_id, number)
    vectors, target, options = _fold_inputs(dataset, encoder, seed)
    train = folds[number]["train"]
    return prepare_view(vectors.iloc[train], target.iloc[train], vectors, vectors.attrs["embedding_groups"],
                        view, {**options, "warm_start": warm_start,
                               "prepared_cache": cache_path(dataset_id, encoder, warm_start=warm_start)})


def run(dataset_id, encoder, *, outer_fold=None, cpus=None):
    """Prepare all five outer-training partitions of one dataset/encoder for both views."""
    from decisionlift.core.platform import allocated_cpus, check_if_present
    from decisionlift.core.utils import paths

    if paths.on_cluster() and not _platform.job_context()["job_id"]:
        raise RuntimeError("Probe preparation needs a CPU allocation")
    check_if_present()
    warm = warm_start_setting()
    dataset, folds, seed = _fold_plan(dataset_id, outer_fold)
    processes, threads = view_plan(dataset.metadata.text_columns, allocated_cpus() if cpus is None else cpus)
    if processes == 1:
        vectors, target, options = _fold_inputs(dataset, encoder, seed)
        groups = vectors.attrs["embedding_groups"]
        options.update(warm_start=warm, prepared_cache=cache_path(dataset_id, encoder, warm_start=warm))
    del dataset  # Parallel workers each read their own embeddings. Never load a third matrix here.
    for number, fold in enumerate(folds):
        if outer_fold is not None and number != outer_fold:
            continue
        if processes > 1:
            run_views(_prepare_stored_view, [(dataset_id, encoder, number, view, warm) for view in VIEWS],
                      processes=processes, threads=threads)
        else:
            train = fold["train"]
            run_views(prepare_view, [(vectors.iloc[train], target.iloc[train], vectors, groups, view, options)
                                     for view in VIEWS], processes=1, threads=threads)
        print(f"{dataset_id}/{encoder}: outer fold {number} prepared "
              f"({processes} process(es) x {threads} thread(s))", flush=True)


def verify_prepared(dataset, encoder, artifact_id, *, fold_number=None, views=VIEWS):
    """Read both probe views for every exact outer fold and verify their rows and probabilities."""
    from decisionlift.core.utils.config import load_yaml
    from decisionlift.core.utils.serialization import text_value
    from decisionlift.evaluations.common.protocol import shared_splits

    seed = load_yaml("B3")["random_seed"]
    warm = warm_start_setting()
    split = shared_splits(dataset, seed=seed)
    rows = pd.Index([f"csv:{i}" for i in range(len(dataset.frame))])
    task = dataset.metadata.task_type
    targets = dataset.frame[dataset.metadata.target]
    columns = list(dataset.metadata.text_columns)
    groups = [[f"frozen_e5__text_{i:03d}__{j:03d}" for j in range(encoder["dimensions"])]
              for i in range(len(columns))]
    present = [dataset.frame[col].map(text_value).notna().to_numpy() for col in columns]
    width = output_width(task, dataset.metadata.classes)
    path = cache_path(dataset.metadata.dataset_id, encoder["encoder_id"], warm_start=warm)
    keys = []
    if fold_number is not None and (type(fold_number) is not int or fold_number not in range(len(split["folds"]))):
        raise ValueError("Invalid probe verification fold")
    if not views or not set(views) <= set(VIEWS):
        raise ValueError("Unknown probe verification view")
    for number, fold in enumerate(split["folds"]):
        if fold_number is not None and fold_number != number:
            continue
        train = fold["train"]
        for view in views:
            key = identity(rows[train], targets.iloc[train], groups, view, task, seed, [artifact_id],
                           classes=dataset.metadata.classes, warm_start=warm)
            cached = read(path, key)
            if cached is None:
                raise ValueError(f"Missing prepared {view} supervised probe partition")
            table, diagnostics = cached
            blocks = ([(f"text_{i:03d}", mask) for i, mask in enumerate(present)]
                      if view == "per_column" else [("all_text", np.any(present, axis=0))])
            names = [f"probe__{name}__p_{j:02d}" for name, _ in blocks for j in range(width)]
            if (not table.index.is_unique or set(table.index) != set(rows)
                    or list(table.columns) != names):
                raise ValueError("Prepared probe rows or probability columns differ")
            if [entry["block"] for entry in diagnostics] != [name for name, _ in blocks]:
                raise ValueError("Missing or misordered prepared probe diagnostics")
            values = table.loc[rows].to_numpy(dtype=float)
            for i, (_, mask) in enumerate(blocks):
                entry = diagnostics[i]
                evidence = entry.get("convergence", {})
                fits = evidence.get("fits")
                iterations = evidence.get("max_iterations")
                if (entry.get("training_rows") != int(mask[train].sum())
                        or evidence.get("iteration_limit") != MAX_ITER
                        or type(fits) is not int or fits < 0 or type(iterations) is not int
                        or not 0 <= iterations <= MAX_ITER or (fits == 0 and iterations != 0)):
                    raise ValueError("Invalid prepared probe convergence evidence")
                block = values[:, i * width:(i + 1) * width]
                if not mask[train].any():
                    # A field absent from every training row has no fitted probe.
                    if not np.isnan(block).all():
                        raise ValueError("Prepared probe supplies predictions without training text")
                    continue
                observed = block[mask]
                if (not np.isnan(block[~mask]).all() or not np.isfinite(observed).all()
                        or np.any((observed < 0) | (observed > 1))
                        or (width > 1 and not np.allclose(observed.sum(axis=1), 1, atol=1e-6, rtol=0))):
                    raise ValueError("Prepared probe probabilities or missingness differ")
            keys.append(key)
    return keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--fold", type=int, choices=range(5), help="Prepare one independent outer fold")
    parser.add_argument("--progress", action="store_true", help="Log fit timings and convergence")
    parser.add_argument("--cpus", type=int, help="CPUs to use (default: the allocation)")
    args = parser.parse_args()
    if args.progress:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(args.dataset, args.encoder, outer_fold=args.fold, cpus=args.cpus)


if __name__ == "__main__":
    main()
