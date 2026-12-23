"""Native systems must get the same raw fields on both sides of the comparison."""

from types import SimpleNamespace

import pandas as pd
import pytest

from decisionlift.evaluations.common import campaign, features, qualification, widths
from study.group_b_export import native_decision_gains


def test_native_plan_has_a_raw_control_and_one_arm_per_decision_model():
    arms = campaign.benchmark_plan(cohort="open_weight", only_phase="B4")
    controls = [a for a in arms if not a["provider"]]
    augmented = [a for a in arms if a["provider"]]
    assert len(controls) == 54 and len(augmented) == 864
    assert {a["feature_set"] for a in controls} == {"original_features"}
    assert {a["feature_set"] for a in augmented} == {features.NATIVE_PLUS_DECISION}
    assert all(campaign.experiment_versions(a) == {"B4/native_decisions": 1} for a in augmented)
    assert all(a["view"] == "probabilities" for a in augmented if a["dataset_id"].startswith("REG_"))
    plan = qualification.profile_plan(arms, cohort="open_weight")
    assert len(plan) == 24
    for model in {a["model"] for a in arms}:
        for name in features.NATIVE_FEATURE_SETS:
            assert len([a for a in plan if a["model"] == model and a["feature_set"] == name]) == 4
    spec = campaign.prediction_artifact_spec(augmented[0])
    assert (spec["component"], spec["component_kind"]) == (augmented[0]["provider"], "decision")


def test_completion_excludes_deferred_native_extension(monkeypatch):
    from decisionlift.core.utils import config
    from decisionlift.evaluations.common import spec

    arms = campaign.benchmark_plan(cohort="open_weight", only_phase="B4")
    monkeypatch.setattr(campaign, "benchmark_plan", lambda **kw: arms)
    cells = spec.benchmark_cells("open_weight")
    assert len(cells) == 54
    assert {owner for _, owner, _ in cells} == {a["model"] for a in arms}
    monkeypatch.setattr(config, "load_yaml", lambda name: {"candidate_combinations": features.NATIVE_FEATURE_SETS})
    assert len(spec.benchmark_cells("open_weight")) == 54 + 16 * 18


def test_native_numeric_block_preserves_rows_and_does_not_add_flags():
    df = pd.DataFrame({"n": [2, 1], "review": [None, "good"]})
    data = SimpleNamespace(frame=df, features=df, metadata=SimpleNamespace(
        text_columns=["review"], non_text_columns=["n"], task_type="binary_classification"))
    base = features.original_features(data)
    other = features.add_text_presence(base[["n"]], data)
    other["answer"] = [float("nan"), .75]
    other.attrs["feature_artifact_ids"] = ["joint", "per_column"]
    matrix = features.augment_original_features(data, [("provider", other)])
    pd.testing.assert_frame_equal(matrix[base.columns], base)
    assert matrix.columns.tolist() == ["n", "review", "provider__answer"]
    assert matrix.attrs["feature_artifact_ids"] == ["joint", "per_column"]
    assert widths.feature_width(data.metadata, {"feature_set": features.NATIVE_PLUS_DECISION,
                                                "provider": "provider"}) == len(matrix.columns)
    with pytest.raises(ValueError, match="row identities"):
        features.augment_original_features(data, [("provider", other.iloc[::-1])])
    with pytest.raises(ValueError, match="one decision"):
        features.augment_original_features(data, [])


def test_native_gain_requires_five_matched_folds_and_a_common_checkpoint():
    rows = []
    for model in ["tabstar", "ag_mm"]:
        for provider, gain in [(None, 0), ("dm", 0.02), ("other", -0.02)]:
            for fold in range(5):
                rows.append(dict(phase="B4", feature_set=features.NATIVE_FEATURE_SETS[int(bool(provider))],
                                 task_type="binary_classification", metric="roc_auc", model_id=model,
                                 checkpoint_id=model, pairing_identity=model, provider=provider,
                                 split_id="same", dataset_id="dataset", outer_fold=fold, value=.7 + gain))
    df = pd.DataFrame(rows)
    out = native_decision_gains(df)
    assert len(out) == 4
    assert out[out.provider.eq("dm")].gain.to_list() == pytest.approx([.02, .02])
    assert out[out.provider.eq("other")].gain.to_list() == pytest.approx([-.02, -.02])
    assert len(native_decision_gains(df.iloc[:-1])) == 3
    assert native_decision_gains(df[df.provider.isna()]).empty
    df.loc[5, "checkpoint_id"] = "different"
    with pytest.raises(ValueError, match="checkpoint_id"):
        native_decision_gains(df)
