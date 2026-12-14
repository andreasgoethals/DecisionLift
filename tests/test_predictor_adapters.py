"""Real data-boundary and orchestration checks; no checkpoint imports or ML fits."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from decisionlift.core.metadata import LoadedDataset, extract_metadata
from decisionlift.core.utils.config import load_yaml
from decisionlift.evaluations.common.campaign import benchmark_plan, run_arm
from decisionlift.evaluations.common.features import original_features
from decisionlift.evaluations.common.predictors import (
    MAIN_MODELS,
    TEXT_MODELS,
    FoldInput,
    PredictorAdapter,
    _backend,
    _limix_config,
    estimator_factory,
    verify_runtime,
)


@pytest.fixture
def dataset():
    frame = pd.DataFrame(
        {
            "amount": [1.0, np.nan, 4.0],
            "category": ["x", None, "x"],
            "text": ["first", "", "last"],
            "target": ["b", "a", "b"],
        }
    )
    official = {"target": "target", "task_type": "cls", "num_classes": 2}
    meta = extract_metadata(
        frame, official, dataset_id="fixture", dataset_name="Fixture", text_columns=["text"]
    )
    return LoadedDataset(frame, meta, official, {"data_identity": "fixture"}, [])


def test_category_vocabulary_is_train_only_and_missing_stays_missing():
    train = pd.DataFrame({"n": [1, np.nan], "c": ["train", None]})
    test = pd.DataFrame({"n": [999, np.nan], "c": ["test_only", "train"]})
    encoder = FoldInput().fit(train)
    assert encoder.vocabulary_["c"] == {'"train"': 0}
    result = encoder.transform(test)
    assert np.isnan(result.loc[0, "c"]) and result.loc[1, "c"] == 0
    assert np.isnan(result.loc[1, "n"])
    assert "test_only" not in str(encoder.vocabulary_)
    assert encoder.transform(train, strings=True).loc[1, "c"] == "null"


def test_numeric_training_column_accepts_missing_and_malformed_query_values():
    train = pd.DataFrame({"amount": pd.array([1.5, None, -2], dtype="Float64")})
    test = pd.DataFrame({"amount": ["-3.45", "2e1", "9.4 oz", "-", None, np.inf]}, index=range(6, 12))
    transformed = FoldInput().fit(train).transform(test)
    assert transformed.index.equals(test.index)
    np.testing.assert_allclose(transformed.amount, [-3.45, 20, np.nan, np.nan, np.nan, np.nan])

    # Benchmark folds share one frame's dtype. A mixed unit column stays categorical.
    mixed = pd.DataFrame({"amount": ["9.4 oz", "-", "37 in"]})
    encoder = FoldInput().fit(mixed.iloc[:2])
    assert encoder.categorical_ == ["amount"]
    assert np.isnan(encoder.transform(mixed.iloc[2:]).amount.iloc[0])


@pytest.mark.parametrize("model_id", MAIN_MODELS + TEXT_MODELS)
@pytest.mark.parametrize(
    "task", ["binary_classification", "multiclass_classification", "regression"]
)
def test_adapters_preserve_all_rows_classes_and_original_text_only_for_baselines(
    dataset, model_id, task
):
    if task == "multiclass_classification":
        dataset.frame["target"] = ["a", "b", "c"]
        dataset.metadata = replace(dataset.metadata, task_type=task, classes=("a", "b", "c"))
    elif task == "regression":
        dataset.frame["target"] = [0.2, 0.4, 0.8]
        dataset.metadata = replace(dataset.metadata, task_type=task, classes=())
    calls = []

    class Backend:
        def fit(self, x, y):
            assert len(x) == len(dataset.frame) == len(y)
            assert list(x.index) == list(y.index)
            if model_id in TEXT_MODELS:
                assert x["text"].tolist() == dataset.frame["text"].tolist()
                assert y.tolist() == dataset.frame["target"].tolist()
                self.classes_ = list(reversed(dataset.metadata.classes))
            else:
                assert "text" not in x
                self.classes_ = list(reversed(range(len(dataset.metadata.classes))))
            calls.append(len(x))

        def predict_proba(self, x):
            # Reversed class vocabulary: only its first column is one.
            p = np.zeros((len(x), len(self.classes_)))
            p[:, 0] = 1
            return p

        def predict(self, *args, **kwargs):
            if model_id == "limix_2":
                assert len(args[0]) == len(args[1]) == len(dataset.frame)
                assert kwargs["task_type"] == (
                    "Regression" if task == "regression" else "Classification"
                )
                return (
                    np.zeros(len(args[2]))
                    if task == "regression"
                    else np.tile(
                        [1 / len(dataset.metadata.classes)] * len(dataset.metadata.classes),
                        (len(args[2]), 1),
                    )
                )
            return np.zeros(len(args[0]))

    features = original_features(dataset)
    if model_id in MAIN_MODELS:
        features = features.drop(columns="text")
    adapter = PredictorAdapter(
        model_id, dataset.metadata, {}, backend_loader=lambda *args: Backend()
    )
    adapter.fit(features, dataset.frame.target)
    assert adapter.n_training_rows_ == len(features)
    if task == "regression":
        assert adapter.predict(features).shape == (3,)
    else:
        p = adapter.predict_proba(features)
        assert p.shape == (3, len(dataset.metadata.classes))
        if model_id == "limix_2":
            assert adapter.predict(features).tolist() == [dataset.metadata.classes[0]] * len(features)
        else:
            assert (p[:, -1] == 1).all()


def test_no_raw_text_in_main_arm_and_no_model_import_without_permission(dataset):
    adapter = PredictorAdapter(
        "linear", dataset.metadata, {}, backend_loader=lambda *args: pytest.fail("must not load")
    )
    with pytest.raises(ValueError, match="Original text"):
        adapter.fit(dataset.features, dataset.frame.target)
    with pytest.raises(RuntimeError, match="disabled"):
        estimator_factory("tabpfn_3_5", dataset.metadata, {})


def test_registered_plan_four_families_three_original_text_baselines():
    plan = [a for a in benchmark_plan()
            if a["phase"] in ("B1", "B2", "B3", "B4")
            and a["feature_set"] in ("non_text", "non_text_plus_joint", "non_text_plus_per_column",
                                     "non_text_plus_both", "non_text_plus_frozen_e5",
                                     "non_text_plus_tar", "original_features")]
    assert len({a["dataset_id"] for a in plan}) == 18
    assert len(plan) == 18 * len(MAIN_MODELS) * (52 + 6 + 2) + 54
    for model in MAIN_MODELS:
        row = [a for a in plan if a["dataset_id"] == plan[0]["dataset_id"] and a["model"] == model]
        assert len([a for a in row if a["provider"] is None]) == 9
        for provider in load_yaml("extractors")["candidates"]:
            assert len([a for a in row if a["provider"] == provider]) == 3
    text = [a for a in plan if a["model"] in TEXT_MODELS]
    assert len(text) == 54
    assert len([a for a in text if a["provider"] is None]) == 54
    assert "ag_mm" in {a["model"] for a in text}
    with pytest.raises(RuntimeError, match="disabled"):
        run_arm(plan[0], allow_model_runs=True)


@pytest.mark.parametrize("size", [65_535, 65_536, 80_123])
def test_contexttab_large_column_batches_preserve_every_row_and_original_order(size):
    from decisionlift.models.native.contexttab import _column_attention_forward

    class Rows(np.ndarray):
        def new_empty(self, shape):
            return np.empty(shape, dtype=self.dtype)

    rows = np.arange(size * 3, dtype=np.float32).reshape(size, 3).view(Rows)
    calls = []

    def columns(part, attention_mask=None):
        calls.append((len(part), attention_mask))
        return (part - part.mean(axis=1, keepdims=True) + part[:, :1],)

    original = columns(rows)[0]
    calls.clear()
    bounded = _column_attention_forward(columns)
    (result,) = bounded(rows)
    np.testing.assert_array_equal(result, original)
    sizes = [count for count, _ in calls]
    assert sum(sizes) == size
    assert max(sizes) == (size if size <= 65_535 else 8192)
    mask = object()
    calls.clear()
    bounded(rows, mask)
    assert calls == [(size, mask)]
    mask = np.arange(size).reshape(size, 1, 1, 1)
    calls.clear()
    bounded(rows, mask)
    np.testing.assert_array_equal(np.concatenate([m for _, m in calls]), mask)
    assert max(n for n, _ in calls) <= (size if size <= 65_535 else 8192)



def test_constructor_contracts_and_full_context(monkeypatch, tmp_path):
    from decisionlift.core.utils.serialization import file_sha256
    from decisionlift.evaluations.common import predictors as models

    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"fake checkpoint: never imported")
    settings = {
        "seed": 123,
        "device": "cuda",
        "threads": 2,
        "parameters": {},
        "checkpoints": {
            "binary_classification": {"path": str(checkpoint), "sha256": file_sha256(checkpoint)}
        },
        "assets": [{"path": str(checkpoint), "sha256": file_sha256(checkpoint)}],
        "checkpoint_filename": "pinned.pt",
        "pretrain_dataset_or_path": "pinned-tabstar",
    }
    calls = []

    def attention(rows, mask=None):
        return (rows,)

    class Constructor:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.device = 'cuda'
            self.tokenizer = SimpleNamespace(random_seed=42)
            self.model = SimpleNamespace(in_context_encoder=[
                SimpleNamespace(cross_column_layer=SimpleNamespace(forward=attention),
                                cross_row_layer=SimpleNamespace(forward=attention))
            ])

        @classmethod
        def create_default_for_version(cls, version, **kwargs):
            assert version == "V3_5"
            return cls(**kwargs)

    modules = {
        "tabpfn": SimpleNamespace(TabPFNClassifier=Constructor),
        "tabpfn.constants": SimpleNamespace(ModelVersion=SimpleNamespace(V3_5="V3_5")),
        "tabicl": SimpleNamespace(TabICLClassifier=Constructor),
        "sap_rpt_oss": SimpleNamespace(SAP_RPT_OSS_Classifier=Constructor),
        "tabstar.tabstarv1p1_model": SimpleNamespace(TabSTARv1p1Classifier=Constructor),
    }
    monkeypatch.setattr(models.importlib, "import_module", modules.__getitem__)
    encoder = FoldInput().fit(pd.DataFrame({"n": [1, 2], "c": ["a", "b"]}))
    _backend("tabpfn_3_5", "binary_classification", settings, encoder, 9000)
    assert calls[-1]["inference_config"] == {"TRANSFORM_TEXT": False}
    assert calls[-1]["model_path"] == str(checkpoint)
    _backend("tabicl_v2", "binary_classification", settings, encoder, 9000)
    assert calls[-1]["allow_auto_download"] is False
    with pytest.raises(ValueError, match="loaded on cuda"):
        _backend("contexttab", "binary_classification", {**settings, "device": "cpu"}, encoder, 9000)
    model = _backend("contexttab", "binary_classification", settings, encoder, 9000)
    assert calls[-1]["max_context_size"] == 9000 and calls[-1]["bagging"] == 1
    assert model.seed == model.tokenizer.random_seed == 123
    block = model.model.in_context_encoder[0]
    assert block.cross_row_layer.forward is attention
    assert block.cross_column_layer.forward is not attention
    import gc
    from pathlib import Path

    # Slurm can supply both variables. Exercise its precedence and the fallback
    # without inheriting the host's /tmp or a real allocation's scratch space.
    monkeypatch.setenv("SLURM_TMPDIR", str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "not-the-allocation"))
    first = _backend("tabstar", "binary_classification", settings, encoder, 9000)
    first_dir = Path(calls[-1]["output_dir"])
    monkeypatch.delenv("SLURM_TMPDIR")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    second = _backend("tabstar", "binary_classification", settings | {"output_phase": "0"}, encoder, 9000)
    second_dir = Path(calls[-1]["output_dir"])
    assert first_dir != second_dir
    assert first_dir.parent == second_dir.parent == tmp_path
    assert first_dir.is_dir() and second_dir.is_dir()
    (first_dir / "epoch.bin").write_bytes(b"temporary adapter")
    del first
    gc.collect()
    assert not first_dir.exists() and second_dir.is_dir()
    del second
    gc.collect()
    assert not second_dir.exists()
    checkpoint.write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError, match="SHA256"):
        _backend("tabicl_v2", "binary_classification", settings, encoder, 9000)


def test_limix_rejects_context_retrieval_and_runtime_requires_pins(tmp_path):
    config = tmp_path / "inference.json"
    config.write_text(json.dumps({"pipelines": [{"retrieval_config": {"use_retrieval": True}}]}))
    with pytest.raises(ValueError, match="all-training-rows"):
        _limix_config(config)
    with pytest.raises(ValueError, match="pins"):
        verify_runtime({})


def test_limix_backend_uses_torch_device_and_training_only_adapter(monkeypatch, tmp_path):
    from decisionlift.core.utils.serialization import file_sha256
    from decisionlift.evaluations.common import predictors as models
    from decisionlift.models.predictors.limix_preprocessing import TrainOnlyLimiX

    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"never loaded")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "pipelines": [{"retrieval_config": {"use_retrieval": False}}],
                "feature_encoder_mode": "train_unknown_nan",
                "feature_view_strategy": "disabled",
            }
        )
    )
    captured = {}

    class Predictor:
        __module__ = "inference.v2_0.predictor"

        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.get_categorical_features_indices = lambda x: []

    device = SimpleNamespace(type="cuda")
    modules = {
        "inference.predictor": SimpleNamespace(LimiXPredictor=Predictor),
        "torch": SimpleNamespace(device=lambda name: device),
    }
    monkeypatch.setattr(models.importlib, "import_module", modules.__getitem__)
    def pin(path):
        return {"path": str(path), "sha256": file_sha256(path)}

    settings = {
        "seed": 7,
        "device": "cuda",
        "threads": 4,
        "parameters": {},
        "checkpoints": {"regression": pin(checkpoint)},
        "inference_configs": {"regression": pin(config)},
    }
    backend = _backend(
        "limix_2", "regression", settings, FoldInput().fit(pd.DataFrame({"a": [1, 2]})), 2
    )
    assert isinstance(backend, TrainOnlyLimiX)
    assert captured["device"] is device
    assert captured["preprocess_num_jobs"] == 4
    assert captured["use_data_cache"] is False


def test_structured_only_empty_input_reports_actual_fit_width(dataset):
    class Backend:
        def fit(self, x, y):
            assert list(x.columns) == ["__constant_no_non_text_features__"]

    x = dataset.frame.iloc[:, :0]
    adapter = PredictorAdapter("linear", dataset.metadata, {}, backend_loader=lambda *args: Backend())
    adapter.fit(x, dataset.frame.target)
    assert adapter.output_feature_count_ == 1


@pytest.mark.parametrize("shape", ["flat", "column"])
def test_main_classifier_predict_returns_declared_labels_not_codes(dataset, shape):
    """`predict` follows `classes_` (CatBoost returns codes as an (n, 1) column)."""
    dataset.frame["target"] = ["a", "b", "c"]
    dataset.metadata = replace(dataset.metadata, task_type="multiclass_classification",
                               classes=("a", "b", "c"))

    class Backend:
        def fit(self, x, y):
            assert sorted(y.tolist()) == [0, 1, 2]

        def predict(self, x):
            codes = np.array([2, 0, 1])
            return codes.reshape(-1, 1) if shape == "column" else codes

    features = original_features(dataset).drop(columns="text")
    adapter = PredictorAdapter("catboost", dataset.metadata, {}, backend_loader=lambda *args: Backend())
    adapter.fit(features, dataset.frame.target)
    predicted = adapter.predict(features)
    assert predicted.shape == (3,)
    assert predicted.tolist() == ["c", "a", "b"]
