"""B2, B3 and B6 arms pair with B1 baselines: real campaign settings through the real pairing.

The recipes below are built with `campaign.arm_predictor_settings`, `predictor_settings_identity`
and the fold-recipe layout of `protocol.evaluate_cv`; the rows are read by the real
`group_b_export.collect_folds` and paired by `group_b_export._gains`. Scores are invented.
"""

import json

import pytest

from decisionlift.core.provenance import versions
from decisionlift.core.utils.config import load_yaml
from decisionlift.evaluations.common import campaign, predictions, records
from decisionlift.evaluations.common import gains as group_b
from decisionlift.evaluations.common.predictors import predictor_settings_identity

MODEL = "linear"


def _arms():
    plan = [a for a in campaign.benchmark_plan(cohort="open_weight") if a["model"] == MODEL]
    dataset = next(a["dataset_id"] for a in plan if a["phase"] == "B6")
    plan = [a for a in plan if a["dataset_id"] == dataset]
    pick = {
        "B1": next(a for a in plan if a["phase"] == "B1" and a["feature_set"] == "non_text"),
        "B1_decision": next(a for a in plan if a["phase"] == "B1" and a.get("provider")),
        "B2": next(a for a in plan if a["phase"] == "B2" and not a.get("provider")),
        "B3": next(a for a in plan if a["phase"] == "B3" and a["feature_set"] == "non_text_plus_tar"),
        "B6": next(a for a in plan if a["phase"] == "B6"),
    }
    return pick


def _recipe(arm):
    """The fold recipe `run_arm` -> `evaluate_cv` writes for this arm (runtime fixed)."""
    cfg = load_yaml(campaign.ARM_CONFIGS.get(arm["phase"], arm["phase"]))
    settings = campaign.arm_predictor_settings(arm, cfg)
    settings["execution_runtime"] = {"container_id": "seal"}
    representation = {"provider": arm.get("provider"), "view": arm.get("view", "main")}
    if arm.get("encoder"):
        representation["embedding"] = {"encoder_id": arm["encoder"], "pca_scope": arm.get("pca_scope"),
                                       "pca_components_per_column": arm.get("pca_components")}
    if "dropped_text_column" in arm:
        representation["dropped_text_column"] = arm["dropped_text_column"]
    if campaign.experiment_versions(arm) is not None:
        representation["experiment_versions"] = campaign.experiment_versions(arm)
    return {"schema": "resumable-cv-v1", "dataset_id": arm["dataset_id"], "data_identity": "data",
            "task_type": "binary_classification", "task_schema_sha256": "schema", "model_id": arm["model"],
            "checkpoint_id": predictor_settings_identity(settings), "feature_set": arm["feature_set"],
            "representation_recipe": representation, "estimator_settings": settings,
            "split_id": "split", "protocol_versions": versions("B1/protocol")}


def test_b2_b3_b6_settings_share_the_b1_predictor_identity():
    arms = _arms()
    ids = {name: _recipe(arm)["checkpoint_id"] for name, arm in arms.items()}
    assert len(set(ids.values())) == 1, ids
    # The B1 identity is unchanged: catalogue and B1 versions only, no experiment field.
    b1 = _recipe(arms["B1"])
    assert b1["estimator_settings"]["versions"] == versions("B1/models", "B1")
    assert "experiment_versions" not in b1["representation_recipe"]
    # Each other experiment still identifies its own folds through its version.
    assert _recipe(arms["B2"])["representation_recipe"]["experiment_versions"] == versions("B2")
    assert _recipe(arms["B6"])["representation_recipe"]["experiment_versions"] == versions(
        "B6/text_column_refits")


@pytest.mark.parametrize("study", ["B2", "B3", "B6"])
def test_cross_phase_arms_pair_with_b1_baselines(monkeypatch, study):
    from study import group_b_export

    arms = _arms()
    by_phase = {"B1": [arms["B1"], arms["B1_decision"]], study: [arms[study]]}
    stored = {}

    class Record:
        def __init__(self, body):
            self.body = body

        def read_text(self, encoding=None):
            return json.dumps(self.body)

    def all_recipes(phase):
        out = []
        for arm in by_phase.get(phase, []):
            for fold in range(5):
                recipe = {**_recipe(arm), "outer_fold": fold}
                value = 0.7 + (0.02 if arm["feature_set"] != "non_text" else 0) + fold / 1000
                stored[json.dumps(recipe, sort_keys=True)] = [Record({
                    "metadata": {"prediction_role": "outer_test", "n_train": 10,
                                 "representation_feature_count": 3},
                    "scores": {"metrics": {"roc_auc": value}},
                    "timing": {"stages": {}}, "run": {"commit": "c"}})]
                out.append(recipe)
        return out

    monkeypatch.setattr(predictions, "iter_unique_recipes", all_recipes)
    monkeypatch.setattr(records, "completed_fold",
                        lambda recipe, phase: stored[json.dumps(recipe, sort_keys=True)])
    folds = group_b_export.collect_folds(group_b_export.STUDIES[study]["phases"])
    head = group_b.headline(folds)
    assert set(head.phase) == {"B1", study}
    paired, gains = group_b_export._gains(head)
    other = gains[gains.representation.eq(group_b.representation(
        {**arms[study], "model_id": MODEL, "pca_components": arms[study].get("pca_components", 0)}))]
    assert len(other) == 1 and other.raw_gain.iloc[0] == pytest.approx(0.02)
