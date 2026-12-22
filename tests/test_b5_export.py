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
