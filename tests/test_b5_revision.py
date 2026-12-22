"""Verify B5's extension without changing the saved sampling or the other comparisons."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from decisionlift.core.utils.serialization import digest
from decisionlift.evaluations.common import b5_preparation, campaign, data_efficiency, qualification
from decisionlift.evaluations.common.predictors import PredictorAdapter, predictor_settings_identity


def test_ten_nested_draws_keep_thirty_classes_and_the_original_test_folds():
    cfg = data_efficiency.config()
    y = np.arange(600) % 30
    folds = [{"train": np.flatnonzero(np.arange(len(y)) // 30 % 5 != k).tolist(),
              "test": np.flatnonzero(np.arange(len(y)) // 30 % 5 == k).tolist()} for k in range(5)]
    parent = {"rows": len(y), "folds": folds}
    parent["split_id"] = digest(parent)
    identities = set()
    for draw in range(10):
        sizes = [32, 64, 128] if draw < 5 else [32, 64]
        samples = [data_efficiency.subsample_specification(
            parent, y, size, draw, seed=cfg["sampling_seed"], classes=list(range(30)),
        ) for size in sizes]
        for sample in samples:
            identities.add(sample["split_id"])
            assert sample["subsample"]["missing_classes_by_fold"] == [[]] * 5
        for number, fold in enumerate(folds):
            parts = [sample["folds"][number] for sample in samples]
            assert all(p["test"] == fold["test"] for p in parts)
            train = [set(p["train"]) for p in parts] + [set(fold["train"])]
            assert all(a < b for a, b in zip(train, train[1:]))
            assert len(train[0]) == 32 and len(set(y[list(train[0])])) == 30
    assert len(identities) == 25


def test_v3_changes_only_the_linear_regression_curve():
    cfg = data_efficiency.config()
    old = data_efficiency.legacy_config(cfg)
    assert old["training_sizes"] == [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    assert old["curves"]["main"]["sizes"] == old["training_sizes"][:5]
    assert old["curves"]["extended"]["sizes"] == old["training_sizes"]
    assert old["sampling_seed"] == cfg["sampling_seed"] == 20261120
    assert "linear_regression" not in old
    assert cfg["training_sizes"][:2] == [32, 64]

    arms = campaign.benchmark_plan(cohort="open_weight", only_phase="B5")
    assert len(arms) == 63_756
    assert sum(a.get("b5_fit_version") == 2 for a in arms) == 26_460
    assert sum(a.get("b5_fit_version") == 3 for a in arms) == 7_938
    v2_cfg = data_efficiency.legacy_config(cfg, version=2)
    assert "input_guard" not in v2_cfg["linear_regression"]
    assert cfg["linear_regression"]["input_guard"] == "training_range"
    for arm in arms:
        ridge = arm["model"] == "linear" and arm["dataset_id"].startswith("REG_")
        revised = ridge or arm["training_size"] < 128
        assert ("regression_estimator" in arm) == ridge
        assert ("b5_fit_version" in arm) == revised
        assert campaign.experiment_versions(arm) == {"B5": 3 if ridge else 2 if revised else 1}
        assert data_efficiency.fit_version(arm["model"], "regression" if ridge else "binary",
                                           arm["training_size"], version=2) == (2 if revised else 1)
    block = [a for a in arms if a["dataset_id"] == "REG_TEXT_BOOK_READABILITY"
             and a["model"] == "linear" and a["training_size"] == 256 and a["draw"] == 1]
    assert len(block) == 21
    settings = [campaign.arm_predictor_settings(a, cfg) for a in block]
    assert len({predictor_settings_identity(s) for s in settings}) == 1
    for arm, fitted in zip(block, settings, strict=True):
        assert fitted["b5_regression"] == cfg["linear_regression"]
        original = {k: v for k, v in arm.items() if k not in ("regression_estimator", "b5_fit_version")}
        previous = campaign.arm_predictor_settings(original, old)
        assert predictor_settings_identity(fitted) != predictor_settings_identity(previous)
        variant = campaign.prediction_artifact_spec(original)["variant"]
        assert campaign.prediction_artifact_spec(arm)["variant"] == variant + "+ridge_v3"
        v2_arm = dict(arm, b5_fit_version=2)
        assert campaign.prediction_artifact_spec(v2_arm)["variant"] == variant + "+ridge_v2"
        v2_settings = campaign.arm_predictor_settings(v2_arm, v2_cfg)
        assert v2_settings == campaign.arm_predictor_settings(v2_arm, cfg)
        assert predictor_settings_identity(fitted) != predictor_settings_identity(v2_settings)
        assert campaign.experiment_versions(original) == {"B5": 1}

    shared = dict(cfg, sample_preparation=b5_preparation.MODE)
    control = next(a for a in block if a.get("pca_scope"))
    assert b5_preparation.shared_control(control, shared)
    assert not b5_preparation.shared_control({k: v for k, v in control.items() if k != "b5_fit_version"}, shared)


@pytest.mark.parametrize("version", [2, 3])
def test_ridge_guard_protects_unsupported_principal_components_and_preserves_columns(version):
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge

    from decisionlift.features.pca.embedding_control import EmbeddingControl

    cfg = data_efficiency.config()
    arm = dict(phase="B5", model="linear", b5_fit_version=version, regression_estimator="ridge")
    settings = campaign.arm_predictor_settings(arm, cfg)
    meta = SimpleNamespace(task_type="regression", classes=(), text_columns=("text",), target="y")
    rng = np.random.default_rng(20261120)
    columns = [f"v_{i}" for i in range(40)]
    train = pd.DataFrame(np.repeat(rng.normal(size=(4, 40)), 8, axis=0), columns=columns)
    train["category"] = [f"group_{i}" for i in range(32)]
    test = pd.DataFrame(rng.normal(size=(6, 40)), columns=columns, index=range(32, 38))
    test["category"] = "unseen"
    y = pd.Series(np.repeat([-2.0, -1.0, 1.0, 2.0], 8))
    adapter = PredictorAdapter("linear", meta, settings)
    model = EmbeddingControl(adapter, [columns], components=32).fit(train, y)
    preprocessor, estimator = adapter.model_.steps
    assert isinstance(estimator[1], Ridge) and estimator[1].alpha == 1.0
    scale = preprocessor[1].named_transformers_["numeric"][-1]
    assert len(scale.scale_) == 33  # 32 PCA columns plus the text-presence flag.
    assert scale.unit_scale_.sum() == 30  # 4 distinct centered vectors span 3 directions.
    assert np.all(scale.scale_[scale.unit_scale_] == 1.0)
    prediction = model.predict(test)
    assert np.isfinite(prediction).all() and np.abs(prediction).max() < 10
    np.testing.assert_allclose(model.predict(test.iloc[:1]), prediction[:1])

    original = campaign.arm_predictor_settings(dict(phase="B1", model="linear"), cfg)
    assert "b5_regression" not in original
    assert isinstance(PredictorAdapter("linear", meta, original).fit(train, y).model_[-1], LinearRegression)
    binary = SimpleNamespace(task_type="binary_classification", classes=(0, 1), text_columns=("text",), target="y")
    classifier = PredictorAdapter("linear", binary, original).fit(train, (y > 0).astype(int))
    assert isinstance(classifier.model_[-1], LogisticRegression)
    with pytest.raises(ValueError, match="Invalid B5 ridge"):
        PredictorAdapter("linear", binary, settings).fit(train, (y > 0).astype(int))


def test_rare_held_out_probabilities_use_only_the_training_range():
    pytest.importorskip("sklearn")
    cfg = data_efficiency.config()
    meta = SimpleNamespace(task_type="regression", classes=(), text_columns=("text",), target="y")
    train = pd.DataFrame({"p": np.linspace(0.00001, 0.00002, 64), "constant": 1.0})
    target = pd.Series(np.linspace(-1, 1, len(train)))
    test = pd.DataFrame({"p": [0.0, 0.00001, 0.00002, 0.0696, np.nan], "constant": 2.0})
    original_test = test.copy()

    def fitted(version):
        arm = dict(phase="B5", model="linear", b5_fit_version=version, regression_estimator="ridge")
        settings = campaign.arm_predictor_settings(arm, cfg)
        return PredictorAdapter("linear", meta, settings).fit(train, target)

    previous, current = fitted(2), fitted(3)
    assert previous.predict(test)[3] > 1000
    np.testing.assert_allclose(previous.predict(train), current.predict(train))
    pred = current.predict(test)
    np.testing.assert_allclose(pred, [pred[1], pred[1], pred[2], pred[2], 0], atol=1e-6)
    assert -1 <= pred[1] < -0.9 and 0.9 < pred[2] <= 1
    np.testing.assert_allclose(current.predict(test.iloc[[3]]), pred[[3]])
    pd.testing.assert_frame_equal(test, original_test)


def test_b0_refuses_a_legacy_linear_profile_for_a_revised_regression():
    cfg = data_efficiency.config()
    arm = dict(phase="B5", dataset_id="D", model="linear", feature_set="non_text",
               training_size=256, draw=1, b5_fit_version=3, regression_estimator="ridge")
    recipe = dict(subsample={"training_size": 256, "draw": 1}, experiment_versions={"B5": 3})
    runtime = {"container_id": "sealed"}
    settings = {"execution_runtime": runtime, "b5_regression": cfg["linear_regression"]}
    metadata = dict(dataset_id="D", model_id="linear", feature_set="non_text", feature_artifact_ids=[],
                    representation_recipe=recipe, estimator_settings=settings)
    qualification.verify_arm_recipe(metadata, arm, [], runtime)
    for changed in (
        {"estimator_settings": {"execution_runtime": runtime}},
        {"estimator_settings": settings | {"b5_regression": data_efficiency.regression_recipe(cfg, 2)}},
        {"representation_recipe": recipe | {"experiment_versions": {"B5": 1}}},
        {"representation_recipe": recipe | {"experiment_versions": {"B5": 2}}},
    ):
        with pytest.raises(ValueError, match="B5 fit version or estimator"):
            qualification.verify_arm_recipe(metadata | changed, arm, [], runtime)
