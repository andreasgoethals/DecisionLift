"""Private B1 inputs for selective acquisition, one held-out fold at a time.

Use the same arm identities, held-out rows and validated FeatureBlocks as B1. The
request ids are local to a dataset and provider. Only an outer split's *training*
keys are initially available to its test rows. No decision answer enters the
selection features, and no model is loaded or called.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from decisionlift.core.registry import dataset
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.serialization import digest, text_value
from decisionlift.evaluations.common.cohorts import arm_recipe_id, cohort_recipes, cohort_record
from decisionlift.evaluations.common.metrics import observed_log_losses
from decisionlift.evaluations.common.predictions import all_recipes, database
from decisionlift.evaluations.common.protocol import shared_splits
from decisionlift.evaluations.common.row_benefit import Pairing, load_decision_block, outer_record

_VIEWS = {"joint": "non_text_plus_joint", "both": "non_text_plus_both"}
_TEXT = (
    "log_length", "missing_fraction", "novelty", "repetition", "log_training_rows", "log_text_fields",
)


@dataclass(frozen=True, slots=True)
class AcquisitionFold:
    """One exact B1 pair. Class labels use the original vocabulary's positions.

    `features` is the pre-call design matrix. `benefit` is the observed baseline
    loss minus augmented loss and can supervise a selector on *other* datasets.
    `keys` has one row per held-out observation and -1 for empty or duplicate slots.
    `row_ids` uses integer positions in the prepared table, matching B1's csv:<i>.
    """

    dataset_id: str
    predictor: str
    provider: str
    view: str
    fold: int
    task_type: str
    classes: tuple
    positive_index: int | None
    y: np.ndarray
    baseline: np.ndarray
    augmented: np.ndarray
    variance: float | None
    row_ids: np.ndarray
    length: np.ndarray
    entropy: np.ndarray | None
    missing_fraction: np.ndarray
    novelty: np.ndarray
    repetition: np.ndarray
    keys: np.ndarray
    training_keys: np.ndarray
    features: np.ndarray
    benefit: np.ndarray
    split_id: str
    baseline_recipe_id: str
    recipe_id: str

    @property
    def feature_names(self):
        return _TEXT + (("entropy", "log_classes") if self.classes else ())


def _text_signals(ds, folds):
    """Count repeats within a field, excluding all other rows in the test batch.

    Empty rows have zero novelty and repetition and a missing fraction of one.
    Factorization supplies equality keys only. Counts are fitted anew for each split.
    """
    n = len(ds.frame)
    fields = ds.metadata.text_columns
    present = np.empty((n, len(fields)), dtype=bool)
    length = np.zeros(n, dtype=np.int64)
    novelty, repetition = np.zeros((2, n), dtype=float)
    for j, field in enumerate(fields):
        text = ds.frame[field].map(text_value).map(str, na_action="ignore")
        codes, values = pd.factorize(text)
        present[:, j] = codes >= 0
        length += text.str.len().fillna(0).to_numpy(dtype=np.int64)
        for train, test in folds:
            counts = np.bincount(codes[train] + 1, minlength=len(values) + 1)
            rows = test[present[test, j]]
            seen = counts[codes[rows] + 1]
            novelty[rows] += seen == 0
            repetition[rows] += np.log1p(seen) / np.log1p(len(train))
    available = present.sum(axis=1)
    denominator = np.maximum(available, 1)
    return present, length, 1 - available / len(fields), novelty / denominator, repetition / denominator


def _request_slots(ds, provider, mode, main, present, ids):
    """Read the exact verified request trace, preserving missing fields."""
    block, reason = load_decision_block(ds.metadata.dataset_id, provider, mode, main)
    if block is None:
        raise FileNotFoundError(f"{ds.metadata.dataset_id}/{provider}/{mode}: {reason}")
    expected = {
        "dataset_id": ds.metadata.dataset_id,
        "data_identity": ds.source["data_identity"],
        "task_schema_sha256": ds.metadata.fingerprint,
        "provider": provider,
        "representation": mode,
    }
    manifest = block.manifest
    if tuple(manifest["text_columns"]) != tuple(ds.metadata.text_columns) or any(
        manifest["identity"][k] != v for k, v in expected.items()
    ):
        raise ValueError("Request trace differs from the frozen dataset, provider or view")
    slots = block.requests.pivot(index="row_id", columns="group", values="request_key")
    groups = ["all_text"] if mode == "joint" else [f"text_{i:03d}" for i in range(present.shape[1])]
    if set(groups) != set(slots.columns) or len(slots) != len(ids) or not ids.isin(slots.index).all():
        raise ValueError("Request trace has unexpected rows or text slots")
    result = slots.loc[ids, groups].to_numpy(dtype=object)
    mask = present.any(axis=1, keepdims=True) if mode == "joint" else present
    if not np.array_equal(pd.notna(result), mask):
        raise ValueError("Request availability differs from original text presence")
    return result, manifest["artifact_id"]


def _encode_requests(joint, separate=None):
    """One namespace for both views, including identical single-field requests."""
    slots = joint if separate is None else np.column_stack((joint, separate))
    ints = pd.factorize(slots.ravel())[0].reshape(slots.shape)
    # Keep joint in the first position even when a later column repeats it.
    for j in range(1, ints.shape[1]):
        duplicate = np.any(ints[:, :j] == ints[:, j, None], axis=1)
        ints[duplicate, j] = -1
    return ints


def _read_arm(recipe, ds, test, y, variance, ids):
    """Validate both sides independently, including labels and ordering."""
    meta, table = outer_record(recipe, "B1")
    classes = list(ds.metadata.classes)
    positive = classes[-1] if ds.metadata.task_type == "binary_classification" else None
    if (meta["fold_recipe_id"] != digest(recipe)
            or meta["prediction_role"] != "outer_test"
            or meta["class_order"] != classes or meta["positive_class"] != positive
            or meta["n_train"] != len(ds.frame) - len(test)
            or any(meta[k] != recipe[k] for k in (
                "dataset_id", "data_identity", "checkpoint_id", "model_id", "feature_set",
                "feature_artifact_ids", "split_id", "outer_fold",
            ))):
        raise ValueError("Prediction metadata differ from the B1 arm or class order")
    if (not table.columns.is_unique
            or not np.array_equal(table.row_id.to_numpy(), ids[test].to_numpy())
            or not np.array_equal(table.y_true.to_numpy(), ds.frame[ds.metadata.target].to_numpy()[test])):
        raise ValueError("Prediction rows or labels differ from the B1 outer test partition")
    if classes:
        cols = [f"p_c{i:03d}" for i in range(len(classes))]
        if set(cols) != {k for k in table if k.startswith("p_c")}:
            raise ValueError("Probability columns differ from the B1 class order")
        values = table[cols].to_numpy(dtype=float)
        loss = observed_log_losses(values, y)
    else:
        values = table.prediction.to_numpy(dtype=float)
        loss = np.square(values - y) / variance
        if not np.isfinite(loss).all():
            raise ValueError("Nonfinite scaled squared error")
    return values, loss


def _select(value, choices, kind):
    if value is None:
        return choices
    if value not in choices:
        raise ValueError(f"Unknown acquisition {kind}: {value}")
    return (value,)


class AcquisitionInputs:
    """Load one prepared dataset. Validate B1 recipes before reading any predictions."""

    def __init__(self, dataset_id, *, cohort=None):
        self.dataset_id = dataset_id
        main = load_yaml("B1")
        self.cohort = cohort_record(cohort, main=main)
        self.providers = tuple(self.cohort["decision_roster"])
        self.predictors = tuple(main["candidate_models"])
        self.main = {**main, "candidate_extractors": list(self.providers)}
        self.ds = ds = dataset(dataset_id).load(allow_download=False)
        self.task_type = ds.metadata.task_type
        self.classes = tuple(ds.metadata.classes)
        self.positive_index = 1 if self.task_type == "binary_classification" else None
        spec = shared_splits(ds, seed=main["random_seed"], folds=5)
        self.split_id = spec["split_id"]
        self._folds = [(np.asarray(f["train"]), np.asarray(f["test"])) for f in spec["folds"]]
        self._ids = pd.Index([f"csv:{i}" for i in range(len(ds.frame))])
        self._present, self._length, self._missing, self._novelty, self._repetition = (
            _text_signals(ds, self._folds)
        )
        target = ds.frame[ds.metadata.target]
        if self.classes:
            self._y = pd.Index(self.classes).get_indexer(target)
            if np.any(self._y < 0):
                raise ValueError("Target outside the B1 vocabulary")
        else:
            self._y = target.to_numpy(dtype=float)

    def _index(self, predictors, providers, views):
        recipes = all_recipes("B1", dataset_id=self.dataset_id)
        if not recipes:
            raise FileNotFoundError(f"Missing private B1 folds in {database(self.dataset_id, 'B1')}")
        features = {"non_text": None, **{_VIEWS[v]: v for v in views}}
        selected = {}
        for r in cohort_recipes(recipes, self.cohort, self.main, phase="B1"):
            model = r["model_id"]
            if model not in predictors or r["feature_set"] not in features:
                continue
            view = features[r["feature_set"]]
            rep = r["representation_recipe"] or {}
            provider = rep.get("provider")
            # Regression features use all nine probabilities. Historical implicit
            # main arms reduced them to a mean and cannot supply this comparison.
            expected = "probabilities" if view and self.task_type == "regression" else "main"
            if rep.get("view", "main") != expected or (view and provider not in providers):
                continue
            if (r["dataset_id"] != self.dataset_id or r["data_identity"] != self.ds.source["data_identity"]
                    or r["task_schema_sha256"] != self.ds.metadata.fingerprint
                    or r["task_type"] != self.task_type or r["split_id"] != self.split_id
                    or type(r["outer_fold"]) is not int or r["outer_fold"] not in range(len(self._folds))):
                raise ValueError("B1 fold belongs to a different dataset or outer partition")
            control = selected.setdefault((model, provider, view), {})
            number = r["outer_fold"]
            if number in control:
                raise ValueError("Ambiguous B1 arm for acquisition")
            control[number] = r
        for model in predictors:
            for provider, view in [(None, None), *((p, v) for p in providers for v in views)]:
                arm = selected.get((model, provider, view), {})
                if set(arm) != set(range(len(self._folds))):
                    raise ValueError(f"Incomplete B1 folds: {self.dataset_id}/{model}/{provider}/{view}")
                if len({arm_recipe_id(r) for r in arm.values()}) != 1:
                    raise ValueError("The B1 arm changes recipe across outer folds")
                if view and any(
                    Pairing.matching_key(r) != Pairing.matching_key(selected[model, None, None][fold])
                    for fold, r in arm.items()
                ):
                    raise ValueError("B1 settings differ between structured and augmented arms")
        return selected

    def _requests(self, provider, views):
        """Load each feature block once, then discard the decision feature matrix."""
        joint, key = _request_slots(self.ds, provider, "joint", self.main, self._present, self._ids)
        artifacts = {"joint": [key]}
        per_field = None
        if "both" in views:
            per_field, separate_key = _request_slots(
                self.ds, provider, "per_column", self.main, self._present, self._ids
            )
            artifacts["both"] = [separate_key, key]
        return _encode_requests(joint, per_field), artifacts

    def _slices(self, keys, views):
        for view in views:
            requests = keys[:, :1] if view == "joint" else keys
            for number, (train, test) in enumerate(self._folds):
                cached = np.unique(requests[train])
                yield view, number, requests[test], cached[cached >= 0]

    def request_counts(self, provider):
        """Inspect call budgets without requiring private prediction payloads."""
        _select(provider, self.providers, "provider")
        keys, _ = self._requests(provider, tuple(_VIEWS))
        rows = []
        for view, number, test, cached in self._slices(keys, _VIEWS):
            required = np.unique(test[test >= 0])
            rows.append(dict(
                dataset_id=self.dataset_id, provider=provider, view=view, fold=number, rows=len(test),
                train_requests=len(cached), test_requests=len(required),
                new_requests=len(np.setdiff1d(required, cached, assume_unique=True)),
                free_rows=int(np.isin(test, np.append(cached, -1)).all(axis=1).sum()),
            ))
        return rows

    def folds(self, *, predictor=None, provider=None, view=None):
        """Stream validated B1 pairs for a full roster or an explicitly named subset."""
        models = _select(predictor, self.predictors, "predictor")
        providers = _select(provider, self.providers, "provider")
        views = _select(view, _VIEWS, "view")
        recipes = self._index(models, providers, views)
        controls = {}
        for name in providers:
            keys, artifacts = self._requests(name, views)
            for mode, i, required, cached in self._slices(keys, views):
                train, test = self._folds[i]
                y = self._y[test]
                variance = None if self.classes else float(np.var(self._y[train]))
                if variance is not None and (not np.isfinite(variance) or variance <= 0):
                    raise ValueError("A positive training variance is required for scaled error")
                for model in models:
                    reference = recipes[model, None, None][i]
                    recipe = recipes[model, name, mode][i]
                    if (reference["feature_artifact_ids"]
                            or recipe["feature_artifact_ids"] != artifacts[mode]):
                        raise ValueError("Request traces do not match B1 feature artifact IDs")
                    if (model, i) not in controls:
                        baseline, loss = _read_arm(reference, self.ds, test, y, variance, self._ids)
                        columns = [
                            np.log1p(self._length[test]), self._missing[test], self._novelty[test],
                            self._repetition[test], np.full(len(test), np.log1p(len(train))),
                            np.full(len(test), np.log1p(self._present.shape[1])),
                        ]
                        entropy = None
                        if self.classes:
                            entropy = -np.sum(
                                baseline * np.log(np.maximum(baseline, 1e-300)), axis=1
                            ) / np.log(len(self.classes))
                            columns.extend((entropy, np.full(len(test), np.log(len(self.classes)))))
                        controls[model, i] = baseline, loss, np.column_stack(columns), entropy
                    baseline, loss, features, entropy = controls[model, i]
                    augmented, observed = _read_arm(recipe, self.ds, test, y, variance, self._ids)
                    yield AcquisitionFold(
                        dataset_id=self.dataset_id, predictor=model, provider=name, view=mode,
                        fold=i, task_type=self.task_type, classes=self.classes,
                        positive_index=self.positive_index, y=y, baseline=baseline, augmented=augmented,
                        variance=variance, row_ids=test, length=self._length[test], entropy=entropy,
                        missing_fraction=self._missing[test], novelty=self._novelty[test],
                        repetition=self._repetition[test], keys=required, training_keys=cached,
                        features=features, benefit=loss - observed, split_id=self.split_id,
                        baseline_recipe_id=arm_recipe_id(reference), recipe_id=arm_recipe_id(recipe),
                    )
