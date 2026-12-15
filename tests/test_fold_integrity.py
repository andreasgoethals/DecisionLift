"""Fold identity, allocation caps and completeness belong to the same comparison."""

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from decisionlift.evaluations.common import cohorts, gains, predictions, row_benefit
from decisionlift.results import headline


def _recipe(fold, **settings):
    return dict(outer_fold=fold, dataset_id="test", split_id="split", checkpoint_id="checkpoint",
                task_schema_sha256="schema", data_identity="input", model_id="linear",
                protocol_versions={"cv": 2}, estimator_settings={"seed": 2, "threads": 8, **settings})


def test_allocation_is_ignored_but_a_second_attempt_is_not_averaged(monkeypatch, tmp_path):
    capped = _recipe(0, output_phase="B2", threads=2, requested_threads=8)
    for identity in (cohorts.arm_recipe_id, cohorts.pairing_identity, row_benefit.Pairing.matching_key):
        assert identity(_recipe(0)) == identity(capped)
        assert identity(_recipe(0)) != identity(_recipe(0, threads=2))
        assert identity(_recipe(0)) != identity(_recipe(0, seed=3))
    rows = [capped, *(_recipe(i) for i in range(1, 5))]
    monkeypatch.setattr(predictions.paths, "results_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(predictions, "recipes", lambda *a, **k: rows)
    (tmp_path / "duplicate.json").write_text(json.dumps({"recipe": capped}), encoding="utf-8")
    unique = predictions.all_recipes("B1")
    assert len(unique) == 5 and len({cohorts.arm_recipe_id(r) for r in unique}) == 1
    rows.append(_recipe(0))
    with pytest.raises(ValueError, match="Conflicting attempts"):
        predictions.all_recipes("B1")


def test_only_empty_interrupted_database_can_resume(tmp_path, monkeypatch):
    path = tmp_path / "test.sqlite3"
    monkeypatch.setattr(predictions, "database", lambda *a: path)
    with closing(sqlite3.connect(path)) as db:
        for query in ("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT)",
                      "CREATE TABLE records(id TEXT PRIMARY KEY, body TEXT, predictions BLOB)"):
            db.execute(query)
            assert predictions.completed(_recipe(0), "B1") is None
            assert not list(predictions.recipes("B1", dataset_id="test"))
        db.execute("INSERT INTO metadata VALUES('schema', 'unexpected')")
        db.commit()
    with pytest.raises(ValueError, match="no folds table"):
        predictions.completed(_recipe(0), "B1")


def test_strict_confidence_needs_every_mode():
    ds = SimpleNamespace(frame=[0, 1], metadata=SimpleNamespace(task_type="regression"))
    source = row_benefit.DecisionInputs(ds, {"candidate_extractors": ["m"]}, require_complete_artifacts=True)
    source.blocks = {("m", "joint"): {"g": (np.array([.6, .7]), None)}, ("m", "per_column"): None}
    assert np.isnan(source.confidence("m", ("joint", "per_column"))).all()
    np.testing.assert_allclose(source.confidence("m", ("joint",)), [.6, .7])


def test_separate_baselines_require_matching_scientific_settings():
    pair = {k: "same" for k in gains.PAIR_KEYS}
    arm = pd.DataFrame([{**pair, "value": .7, "representation": "decision", "pairing_identity": "one"}])
    reference = arm.assign(value=.6, representation="baseline")
    assert gains.fold_gains(arm, reference).raw_gain.item() == pytest.approx(.1)
    with pytest.raises(ValueError, match="pairing_identity"):
        gains.fold_gains(arm, reference.assign(pairing_identity="other"))


def test_decision_vs_best_control_requires_a_matched_comparison():
    control = dict(evaluation="B1", component="plain", kind="predictor", arm="baseline", variant=None,
                   predictor="p", dataset="d", comparison="split", score=.6)
    config = dict(evaluation="B1", decision_arm="both", strong_predictors=dict(
        candidates=["p"], structured_arm="baseline"))
    for identity in (None, "different"):
        decision = dict(control, component="m", kind="decision", arm="both", score=.8, comparison=identity)
        with pytest.raises(ValueError, match="identity"):
            headline.beats_best_structured(pd.DataFrame([control, decision]), config)


def test_reference_ratio_uses_only_registered_datasets():
    scores = pd.DataFrame([dict(dataset=d, predictor="p", arm=arm, variant=None, evaluation=ev, score=value)
                           for d in ("inside", "outside")
                           for arm, ev, value in (("baseline", "B1", .4), ("tar", "B3", .6))])
    data = pd.DataFrame([dict(component="m", dataset=d, predictor="p", raw_gain=g)
                         for d, g in (("inside", .1), ("outside", .9))])
    ratio = headline.tar_share(scores, data, ["p"], dict(arm="tar", evaluation="B3"),
                               dict(evaluation="B1", baseline_arm="baseline", expected_datasets=["inside"]))
    assert ratio.m == pytest.approx(.5)
