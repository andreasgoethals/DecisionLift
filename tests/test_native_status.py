"""Native-control status is independent of the separately reported optional comparison."""

import pandas as pd

from decisionlift.evaluations.common import cohorts
from study.notebook_views.overview import _native_status


def test_native_controls_and_optional_paired_gains_are_counted_separately(monkeypatch):
    common = dict(phase="B4", dataset_id="d", model="p")
    monkeypatch.setattr(cohorts, "comparison_plan", lambda: [
        dict(common, provider=None), dict(common, provider="a"), dict(common, provider="b")])
    frames = {"folds": pd.DataFrame([
        dict(phase="B4", dataset_id="d", model_id="p", task_type="regression", metric="r2",
             outer_fold=i, feature_set="original_features", value=0.6)
        for i in range(5)])}
    # The Parquet export uses distinct categorical vocabularies for the two columns.
    frames["folds"]["metric"] = pd.Categorical(frames["folds"]["metric"], categories=["r2", "mae"])
    frames["folds"]["task_type"] = frames["folds"]["task_type"].astype("category")
    assert _native_status(frames) == ("verified", "1/1 controls")
    pairs = pd.DataFrame([
        dict(dataset_id="d", model_id="p", provider=model, gain=0.02) for model in ("a", "a", "other")])
    frames["native_decision_gains"] = pairs
    assert _native_status(frames) == ("verified", "1/1 controls · 1/2 optional paired gains")
    pairs.loc[1, "provider"] = "b"
    assert _native_status(frames) == ("verified", "1/1 controls · 2/2 optional paired gains")
    frames["folds"].loc[0, "outer_fold"] = 1
    assert _native_status(frames)[0] == "partial"
