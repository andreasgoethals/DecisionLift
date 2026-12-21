"""Synthetic B5 inputs test the real PCA and cross-fitted probe outside production."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from decisionlift.core import platform, registry
from decisionlift.core.metadata import LoadedDataset, TaskMetadata
from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import digest
from decisionlift.evaluations.common import b5_preparation as prep
from decisionlift.evaluations.common import (
    campaign,
    data_efficiency,
    label_probe,
    protocol,
    qualification,
)
from decisionlift.evaluations.common.features import EMBEDDING_BASELINE, SUPERVISED_PROBE
from decisionlift.features.extraction import text_embeddings
from decisionlift.platform.vsc import b5_handoff, benchmark_jobs


@pytest.fixture
def sample(isolated_output, monkeypatch):
    cfg = data_efficiency.config() | {"version": 2, "sample_preparation": prep.MODE}
    arm = dict(dataset_id="fixture", phase="B5", model="linear", training_size=32, draw=0, b5_fit_version=2,
               provider=None, encoder="e5_small_v2", feature_set=EMBEDDING_BASELINE,
               pca_scope="per_column", pca_components=2)
    metadata = TaskMetadata("fixture", "Fixture", "y", "binary_classification", (0, 1),
                            ("text",), ("structured",))
    frame = pd.DataFrame(dict(text="value", structured=range(65), y=np.arange(65) % 2))
    frame.loc[2, "text"] = None
    dataset = LoadedDataset(frame, metadata, {}, {"data_identity": "fixture-v1"}, [])
    vectors = pd.DataFrame(np.random.default_rng(42).normal(size=(65, 3)).astype("float32"),
                           columns=list("abc"), index=[f"csv:{i}" for i in range(65)])
    vectors.iloc[2] = np.nan
    vectors.attrs.update(embedding_groups=[list("abc")], feature_artifact_ids=["fixture-embedding"])
    root = paths.staging_root() / paths.PROJECT_NAME
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(platform, "job_context", lambda: {"job_id": "test"})
    monkeypatch.setattr(data_efficiency, "config", lambda: cfg)
    monkeypatch.setattr(campaign, "benchmark_plan", lambda **kw: [arm | {"model": kw["only_model"]}])
    for module in (registry, campaign):
        monkeypatch.setattr(module, "load_catalog", lambda: {"datasets": [{"id": "fixture"}]})
        monkeypatch.setattr(module, "load_dataset", lambda *a, **kw: dataset)
    monkeypatch.setattr(text_embeddings, "load", lambda *a, **kw: vectors)
    return SimpleNamespace(arm=arm, cfg=cfg, data=dataset, vectors=vectors, root=root)


@pytest.mark.parametrize(("kind", "task"), [
    (EMBEDDING_BASELINE, "binary_classification"),
    (SUPERVISED_PROBE, "binary_classification"),
    (SUPERVISED_PROBE, "multiclass_classification"),
    (SUPERVISED_PROBE, "regression"),
])
def test_shared_and_inline_fits_agree_across_predictors(sample, monkeypatch, kind, task):
    arm, cfg = sample.arm, sample.cfg
    if task != "binary_classification":
        classes = () if task == "regression" else (0, 1, 2)
        sample.data.metadata = replace(sample.data.metadata, task_type=task, classes=classes)
        sample.data.frame["y"] = np.arange(65) % 3 if classes else np.linspace(-1., 1., 65)
    if kind == SUPERVISED_PROBE:
        arm.update(feature_set=kind, probe_view="per_column")
        del arm["pca_scope"], arm["pca_components"]
    real_load = campaign.load_yaml

    def load(name):
        if name == "B5":
            return cfg
        if name == "0/debug":
            return {"full_fold_profile_enabled": True}
        return real_load(name)

    monkeypatch.setattr(campaign, "load_yaml", load)
    monkeypatch.setattr(campaign, "arm_predictor_settings", lambda *a, **kw: {"device": "cpu"})
    monkeypatch.setattr(qualification, "execution_runtime", lambda: {})
    monkeypatch.setattr(qualification, "profile_fold_number", lambda arm: 0)
    monkeypatch.setattr(qualification, "save_profile", lambda *a, **kw: None)
    observed = []

    def evaluate(dataset, features, factory, **options):
        fold = options["specification"]["folds"][0]
        train, test = fold["train"], fold["test"]
        model = factory().fit(features.iloc[train].copy(), dataset.frame.y.iloc[train])
        held_out = model.transform(features.iloc[test].copy())
        if kind == SUPERVISED_PROBE and model.table_ is not None:
            assert list(model.table_.index) == list(features.iloc[train + test].index)
        observed.append((model.estimator.training, held_out, options["representation_recipe"]))
        return []

    class Predictor:
        def fit(self, x, y):
            self.training = x.copy()

    monkeypatch.setattr(campaign, "estimator_factory", lambda *a, **kw: Predictor)
    monkeypatch.setattr(protocol, "evaluate_cv", evaluate)
    cfg.pop("sample_preparation")
    campaign.run_arm(arm, allow_model_runs=True, profile=True)
    assert "preparation" not in observed[0][2]["subsample"]
    cfg["sample_preparation"] = prep.MODE
    label_probe._BLOCK_MEMO.clear()  # Prepare independently from the reference fit.
    with pytest.raises(ValueError, match="requires a prepared sample"):
        campaign.run_arm(arm, allow_model_runs=True, profile=True)
    outer_fold = 0 if kind == SUPERVISED_PROBE else None
    actual_sample = data_efficiency.sampled_split
    drawn = []

    def tracked_sample(*args):
        drawn.append(actual_sample(*args))
        return drawn[-1]

    monkeypatch.setattr(data_efficiency, "sampled_split", tracked_sample)
    with (
        campaign.task_cache(),
        prep.prepare_sample(arm, scratch=sample.root, allow_model_runs=True,
                            outer_fold=outer_fold) as prepared,
    ):
        assert prepared.seconds > 0
        # A consumer must read the prepared data. No predictor may silently refit.
        def no_fit(*args, **kwargs):
            pytest.fail("A shared B5 transformation was refitted")

        monkeypatch.setattr(label_probe.SupervisedProbe, "fit_transform", no_fit)
        monkeypatch.setattr("sklearn.decomposition.PCA.fit", no_fit)
        for model in ("linear", "catboost"):
            campaign.run_arm(arm | {"model": model}, allow_model_runs=True, profile=True, b5_prepared=prepared)
        for train, test, representation in observed[1:]:
            pd.testing.assert_frame_equal(train, observed[0][0], check_exact=True)
            pd.testing.assert_frame_equal(test, observed[0][1], check_exact=True)
            assert representation["subsample"]["preparation"] == prep.MODE
            if kind == SUPERVISED_PROBE:
                assert representation["probe"]["fitted_on"] == "cpu_prepared_sampled_training"
    assert not prepared.path.parent.exists()
    assert len(drawn) == 1  # CPU preparation and both downstream predictors share this draw.


def test_b5_sample_cache_isolates_views_and_revalidates_inputs(sample, monkeypatch):
    cfg, arm, data = sample.cfg, sample.arm, sample.data
    parent = prep.shared_splits(data, seed=cfg["random_seed"])
    direct = data_efficiency.sampled_split
    expected = direct(data, arm, cfg, parent)
    draws = []

    def tracked(*args):
        draws.append(args[1]["draw"])
        return direct(*args)

    monkeypatch.setattr(data_efficiency, "sampled_split", tracked)
    with campaign.task_cache():
        for view in (arm, arm | {"model": "catboost"}, arm | {"encoder": "other"}):
            split = campaign._sampled_split(data, view, cfg, parent)
            assert split == expected
            split["folds"][0]["train"].clear()
            split["folds"][1]["test"].clear()
            split["subsample"]["missing_classes_by_fold"][0].append("bad")
        assert draws == [0]
        for changed, config in ((arm | {"training_size": 48}, cfg), (arm | {"draw": 1}, cfg),
                                (arm, cfg | {"sampling_seed": 1})):
            result = campaign._sampled_split(data, changed, config, parent)
            assert result == direct(data, changed, config, parent)
            assert result["split_id"] != expected["split_id"]
        assert draws == [0, 0, 1, 0]
        data.frame.loc[[0, 1], "y"] = [1, 0]
        assert campaign._sampled_split(data, arm, cfg, parent) == direct(data, arm, cfg, parent)
        data.source["data_identity"] = "fixture-v2"
        parent = prep.shared_splits(data, seed=cfg["random_seed"])
        assert campaign._sampled_split(data, arm, cfg, parent) == direct(data, arm, cfg, parent)
        assert len(draws) == 6
        parent["folds"][0]["train"].reverse()
        with pytest.raises(ValueError, match="parent split checksum"):
            campaign._sampled_split(data, arm, cfg, parent)
        parent["folds"][0]["train"].reverse()
    assert len(draws) == 7
    for _ in range(2):
        campaign._sampled_split(data, arm, cfg, parent)
    assert len(draws) == 9


def test_b5_sample_cache_bounds_memory_and_bypasses_oversized_inputs(sample, monkeypatch):
    cfg, arm, data = sample.cfg, sample.arm, sample.data
    parent = prep.shared_splits(data, seed=cfg["random_seed"])
    direct = data_efficiency.sampled_split
    draws = []

    def tracked(*args):
        draws.append(args[1]["draw"])
        return direct(*args)

    monkeypatch.setattr(data_efficiency, "sampled_split", tracked)
    monkeypatch.setattr(data_efficiency.SampleCache, "MAX_POSITIONS", 2 * 5 * arm["training_size"])
    with campaign.task_cache():
        for draw in (0, 1, 0, 2, 1):
            view = arm | {"draw": draw}
            result = campaign._sampled_split(data, view, cfg, parent)
            assert result == direct(data, view, cfg, parent)
        assert draws == [0, 1, 2, 1]  # 2 displaced the least recently used draw, 1.
        monkeypatch.setattr(data_efficiency.SampleCache, "MAX_ROWS", len(data.frame) - 1)
        for _ in range(2):
            assert campaign._sampled_split(data, arm, cfg, parent) == direct(data, arm, cfg, parent)
        assert draws[-2:] == [0, 0]


def test_adjacent_samples_reuse_only_the_frozen_inputs_in_a_worker(sample, monkeypatch):
    seen = []

    def load(*args):
        seen.append(args[1]["encoder_id"])
        return sample.vectors

    monkeypatch.setattr(text_embeddings, "load", load)
    arms = [sample.arm | {"draw": draw} for draw in range(2)]
    monkeypatch.setattr(campaign, "benchmark_plan", lambda **kw: arms)
    with campaign.task_cache():
        with prep.prepare_sample(arms[0], scratch=sample.root, allow_model_runs=True) as first:
            assert first.path.is_file()
        with prep.prepare_sample(arms[1], scratch=sample.root, allow_model_runs=True) as second:
            assert not first.path.exists()
            assert first.identity != second.identity
        assert not second.path.exists()
    assert seen == [sample.arm["encoder"]]


def test_refuse_wrong_sample_or_corrupt_file_and_cleanup_on_exception(sample):
    cfg, arm = sample.cfg, sample.arm
    parent = prep.shared_splits(sample.data, seed=cfg["random_seed"])
    split = data_efficiency.sampled_split(sample.data, arm, cfg, parent)
    ids = sample.vectors.attrs["feature_artifact_ids"]
    with (
        pytest.raises(RuntimeError, match="interrupted"),
        prep.prepare_sample(arm, scratch=sample.root, allow_model_runs=True, outer_fold=0) as prepared,
    ):
        assert prepared.checked_path(arm, cfg, split, ids, 0) == prepared.path
        for change in ({"draw": 1}, {"training_size": 16}, {"encoder": "other"},
                       {"pca_components": 1}, {"dataset_id": "other"}):
            with pytest.raises(ValueError, match="differs"):
                prepared.checked_path(arm | change, cfg, split, ids, 0)
        for args in ((split, ids, 1), (split, ids, None), (split, ["other"], 0),
                     (split | {"split_id": "other"}, ids, 0)):
            with pytest.raises(ValueError, match="differs"):
                prepared.checked_path(arm, cfg, *args)
        prepared.path.write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="corrupt"):
            prepared.checked_path(arm, cfg, split, ids, 0)
        raise RuntimeError("interrupted")
    assert not prepared.path.parent.exists()


def test_preparation_fails_closed_before_writes(sample, monkeypatch):
    arm, cfg = sample.arm, sample.cfg
    assert not prep.shared_control(arm, {"version": 1})
    assert not prep.shared_control(arm | {"phase": "B2"}, cfg)
    assert not prep.shared_control(arm | {"feature_set": "non_text"}, cfg)
    with pytest.raises(ValueError, match="new B5 version"):
        prep.shared_control(arm, cfg | {"version": 1})
    with (
        pytest.raises(RuntimeError, match="explicit opt-in"),
        prep.prepare_sample(arm, scratch=sample.root),
    ):
        pytest.fail("disabled")
    with (
        pytest.raises(ValueError, match="Invalid B5 outer fold"),
        prep.prepare_sample(arm, scratch=sample.root, outer_fold=True, allow_model_runs=True),
    ):
        pytest.fail("invalid")
    with (
        pytest.raises(ValueError, match="planned control"),
        prep.prepare_sample(arm | {"draw": 97}, scratch=sample.root, allow_model_runs=True),
    ):
        pytest.fail("unplanned")
    monkeypatch.setattr(text_embeddings, "load", lambda *a, **kw: sample.vectors.iloc[::-1])
    with (
        pytest.raises(ValueError, match="row order"),
        prep.prepare_sample(arm, scratch=sample.root, allow_model_runs=True),
    ):
        pytest.fail("wrong rows")
    assert not list(sample.root.glob("b5-*"))


@pytest.fixture
def mindwell(sample, monkeypatch):
    """Simulated separate allocations share only a small temporary project tree."""
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "mindwell")
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "batch_graniterapids")
    monkeypatch.setenv("DECISIONLIFT_DURABLE_ROOT", str(paths.staging_root()))
    monkeypatch.setattr(paths, "native_gpfs_project", lambda root: root == sample.root.parent)
    monkeypatch.setattr(platform, "check_if_present", lambda: {"frozen": True, "source_sha256": "a"})
    monkeypatch.setattr(b5_handoff, "config", lambda: sample.cfg)
    plan = dict(phase="B5", cohort="paper", route={"cluster": "mindwell"}, gpu=True,
                profile_fold=False, b0_release={"sha256": "review"},
                arms=[sample.arm | {"model": "tabpfn_3_5"}], tasks=[{"arms": [0], "workers": 1}])
    return plan


def test_cpu_to_b200_handoff_and_explicit_retirement(sample, mindwell, monkeypatch, tmp_path, capsys):
    request = dict(arm=sample.arm, slot=3, cohort="paper")
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    with pytest.raises(ValueError, match="request changed"):
        b5_handoff.main(["prepare", str(path), "--sha256", "wrong", "--allow-model-runs"])
    b5_handoff.main(["prepare", str(path), "--sha256", digest(request), "--allow-model-runs"])
    result = json.loads(capsys.readouterr().out)
    receipt = result["receipt"]
    assert result["receipt_sha256"] == digest(receipt)
    with pytest.raises(FileExistsError, match="occupied"):
        b5_handoff.prepare_slot(sample.arm, slot=3, cohort="paper", allow_model_runs=True)
    plan = b5_handoff.bind_slots(mindwell, [receipt])
    assert "b5_handoffs" not in mindwell
    body = json.loads(json.dumps(plan | {"frozen": platform.check_if_present()}))
    monkeypatch.setenv("SLURM_JOB_ID", "102")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "gpu_b200")
    split = data_efficiency.sampled_split(sample.data, sample.arm, sample.cfg,
                                          prep.shared_splits(sample.data, seed=sample.cfg["random_seed"]))
    seen = []

    def run(arm, *, b5_prepared, allow_model_runs, profile, cohort, b0_release):
        assert allow_model_runs and not profile and cohort == "paper"
        assert b0_release == mindwell["b0_release"]
        path = b5_prepared.checked_path(arm, sample.cfg, split, ["fixture-embedding"], None)
        assert path.is_file()
        seen.append(path)

    monkeypatch.setattr(benchmark_jobs, "run_arm", run)
    assert not benchmark_jobs.run_arms(body, body["tasks"][0])
    assert len(seen) == 1
    with pytest.raises(RuntimeError, match="batch_graniterapids"):
        b5_handoff.retire_slot(receipt)
    with (
        pytest.raises(ValueError, match="frozen task"),
        b5_handoff.open_slot(body | {"frozen": {"frozen": False}}, sample.arm),
    ):
        pytest.fail("unfrozen")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "batch_graniterapids")
    with pytest.raises(ValueError, match="replaced"):
        b5_handoff.retire_slot(receipt | {"generation": "other"})
    with b5_handoff.open_slot(body | {"gpu": False}, sample.arm), pytest.raises(TimeoutError):
        b5_handoff.retire_slot(receipt)
    assert seen[0].exists()
    b5_handoff.main(["retire", str(seen[0].parent / "receipt.json"), "--sha256",
                     result["receipt_sha256"], "--consumers-finished"])
    assert not seen[0].parent.exists()
    assert benchmark_jobs.run_arms(body | {"gpu": False}, body["tasks"][0])
    assert len(seen) == 1


def test_unqualified_incomplete_or_wrong_hardware_handoff_fails(sample, mindwell, monkeypatch):
    with pytest.raises(ValueError, match="B0-pinned"):
        b5_handoff.bind_slots(mindwell | {"b0_release": None}, [])
    with pytest.raises(ValueError, match="distinct staging slot"):
        b5_handoff.bind_slots(mindwell, [])
    with pytest.raises(ValueError, match="Invalid B5 staging slot"):
        b5_handoff.prepare_slot(sample.arm, slot=b5_handoff.SLOTS, cohort="paper", allow_model_runs=True)
    with pytest.raises(RuntimeError, match="explicit opt-in"):
        b5_handoff.prepare_slot(sample.arm, slot=0, cohort="paper")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "gpu_a100")
    with pytest.raises(RuntimeError, match="batch_graniterapids"):
        b5_handoff.prepare_slot(sample.arm, slot=0, cohort="paper", allow_model_runs=True)
    assert not (sample.root / ".b5-staging").exists()
