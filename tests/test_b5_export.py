"""A named B5 publication must match the study, even in a mixed store."""

import pandas as pd
import pytest

from decisionlift.evaluations.common import cohorts, data_efficiency
from study import group_b_export as exports


@pytest.mark.parametrize("model,task", [
    ("linear", "regression"), ("linear", "binary_classification"), ("catboost", "regression"),
])
def test_current_export_selects_the_right_producer_and_checks_the_estimator(model, task):
    cfg = data_efficiency.config()
    scope = {"decision_model_versions": []}
    for size in cfg["training_sizes"]:
        # All three historical editions may have entries in a single database.
        versions = (2, 3) if size < 128 else (1, 2, 3)
        records = []
        ridge = (model, task) == ("linear", "regression")
        for version in versions:
            settings = {}
            if ridge and version > 1:
                settings["b5_regression"] = data_efficiency.regression_recipe(cfg, version)
            records.append(dict(model_id=model, task_type=task, feature_set="non_text",
                                estimator_settings=settings,
                                representation_recipe={"experiment_versions": {"B5": version},
                                                       "subsample": {"training_size": size}}))
        unversioned = dict(records[0], representation_recipe={"subsample": {"training_size": size}})
        expected = records[-1] if ridge else records[0]
        assert list(cohorts.cohort_recipes([unversioned, *records], scope, {}, phase="B5")) == [expected]
        assert list(cohorts.cohort_recipes([unversioned], scope, {})) == [unversioned]
        wrong = {"b5_regression": data_efficiency.regression_recipe(cfg, 2)}
        with pytest.raises(ValueError, match="regression settings"):
            list(cohorts.cohort_recipes([dict(expected, estimator_settings=wrong)], scope, {}, phase="B5"))


def test_publication_requires_exact_planned_b5_keys_and_metrics():
    plan = pd.DataFrame([
        dict(phase="B5", model="linear", dataset_id="D", feature_set="non_text", training_size=size,
             provider=None, draw=0) for size in (32, 64, 128)])
    folds = pd.DataFrame([
        {**dict.fromkeys(exports.RECIPE_COLUMNS), **arm, "model_id": "linear", "view": "main",
         "task_type": "regression", "outer_fold": fold, "recipe_id": str(arm["training_size"]),
         "n_train": arm["training_size"], "metric": metric, "value": -123. if metric == "r2" else 10.}
        for arm in plan.to_dict("records") for fold in range(5) for metric in ("r2", "rmse")])
    exports._require_b5_panel(folds, plan)
    for changed in (
        folds.assign(draw=1), folds.assign(dataset_id="E"), folds.assign(provider="unexpected"),
        folds.assign(recipe_id=folds.index), folds.assign(metric="rmse"), folds.assign(outer_fold=0),
        folds.assign(n_train=128), folds.assign(value=float("nan")), folds.iloc[1:],
    ):
        with pytest.raises(ValueError, match="B5"):
            exports._require_b5_panel(changed, plan)


@pytest.mark.parametrize("workers", [1, 3])
def test_export_consumes_only_bounded_batches_in_order(monkeypatch, workers):
    submitted = []

    def batches():
        for i in range(13):
            submitted.append(i)
            yield [i]

    monkeypatch.setattr(exports, "_fold_metrics", lambda batch: batch)
    rows = exports._bounded_fold_rows(batches(), workers)
    assert next(rows) == 0
    assert len(submitted) == workers
    assert list(rows) == list(range(1, 13))


def test_fold_snapshots_are_bounded_and_release_before_decode(tmp_path, monkeypatch):
    import hashlib
    import json
    from contextlib import contextmanager

    from decisionlift.core.utils.serialization import digest
    from decisionlift.evaluations.common import predictions as store

    path = tmp_path / "example.sqlite3"
    monkeypatch.setattr(store, "database", lambda *_: path)
    recipes = [dict(dataset_id="d", task_type="regression", draw=i) for i in range(65)]
    with store.connect(path) as db:
        for i, recipe in enumerate(recipes):
            payload = str(i).encode()
            body = dict(metadata=dict(prediction_role="outer_test", fold_recipe_id=digest(recipe)),
                        predictions=dict(sha256=hashlib.sha256(payload).hexdigest()))
            db.execute("INSERT INTO records VALUES (?,?,?)", (str(i), json.dumps(body), payload))
            db.execute("INSERT INTO folds VALUES (?,?,?)",
                       (digest(recipe), json.dumps(recipe),
                        json.dumps([dict(id=str(i), sha256=digest(body))])))
    locks = []

    @contextmanager
    def guard(db):
        assert db == path
        locks.append("open")
        try:
            yield
        finally:
            locks.append("closed")

    monkeypatch.setattr(store, "_gate", guard)
    for i, (recipe, result) in enumerate(store.verified_folds(recipes, "B5")):
        assert locks[-1] == "closed"
        assert result[0][2] == str(i).encode() and recipe == recipes[i]
    assert locks == ["open", "closed"] * 3
    with store.connect(path) as db:
        db.execute("UPDATE records SET predictions=? WHERE id='40'", (b"incorrect",))
    with pytest.raises(ValueError, match="Corrupt prediction"):
        list(store.verified_folds(recipes, "B5"))


def test_late_conflicting_attempt_still_stops_the_export(monkeypatch, tmp_path):
    from decisionlift.evaluations.common import predictions

    recipe = dict(dataset_id="example", outer_fold=0, estimator_settings={"threads": 8})
    retry = dict(recipe, estimator_settings={"threads": 4, "requested_threads": 8})
    monkeypatch.setattr(predictions.paths, "results_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(predictions, "recipes", lambda *a, **k: iter([recipe, recipe, retry]))
    reader = predictions.iter_unique_recipes("B5")
    assert next(reader) == recipe
    with pytest.raises(ValueError, match="Conflicting attempts"):
        next(reader)
