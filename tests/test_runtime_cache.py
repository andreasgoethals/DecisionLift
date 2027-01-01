"""Only this allocation's reproducible scratch leaf may be retired."""

import json

import pytest

from decisionlift.platform.vsc import runtime_cache as cache


def setup(tmp_path, monkeypatch, cluster="mindwell"):
    # Git Bash and some CI runners put pytest's temporary tree under HOME.
    # Simulate the allocation's actual roots without inheriting machine paths.
    for key in ("HOME", "VSC_HOME", "VSC_DATA", "VSC_PROJECT_ROOT", "DECISIONLIFT_DURABLE_ROOT",
                "DECISIONLIFT_PROJECT_ROOT", "VSC_SCRATCH_NODE"):
        monkeypatch.delenv(key, raising=False)
    for name in ("node", "gpfs", "lustre"):
        (tmp_path / name).mkdir()
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_CLUSTER_NAME", cluster)
    monkeypatch.setenv("VSC_SCRATCH_GPFS1", str(tmp_path / "gpfs"))
    monkeypatch.setenv("VSC_SCRATCH_LUSTRE1", str(tmp_path / "lustre"))
    monkeypatch.setenv("VSC_SCRATCH", str(tmp_path / "lustre"))


def test_mindwell_uses_gpfs_and_only_removes_its_owned_leaf(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    own = cache.create()
    other = tmp_path / "gpfs/other-project"
    other.mkdir()
    (own / "compiled-kernel").write_text("rebuildable")
    assert own.parent == tmp_path / "gpfs"
    cache.cleanup(own)
    assert not own.exists() and other.is_dir()
    cache.cleanup(own)  # A repeated exit hook is harmless.


def test_node_local_preferred_and_foreign_job_or_changed_receipt_refused(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch, "wice")
    assert cache.native_root() == tmp_path / "lustre"
    monkeypatch.setenv("VSC_SCRATCH_NODE", str(tmp_path / "node"))
    own = cache.create()
    assert own.parent == tmp_path / "node"
    monkeypatch.setenv("SLURM_JOB_ID", "456")
    with pytest.raises(ValueError, match="escaped"):
        cache.cleanup(own)
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    marker = own / cache.MARKER
    saved = json.loads(marker.read_text())
    marker.write_text(json.dumps({**saved, "uid": "another-owner"}))
    with pytest.raises(ValueError, match="another allocation"):
        cache.cleanup(own)
    assert own.exists()


def test_missing_native_scratch_never_falls_back_to_data_or_project(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    monkeypatch.delenv("VSC_SCRATCH_GPFS1")
    with pytest.raises(ValueError, match="no explicit native scratch"):
        cache.create()
    monkeypatch.delenv("SLURM_JOB_ID")
    with pytest.raises(RuntimeError, match="Slurm allocation"):
        cache.create()


@pytest.mark.parametrize("protected", ["HOME", "VSC_HOME", "VSC_DATA", "VSC_PROJECT_ROOT", "DECISIONLIFT_DURABLE_ROOT",
                                       "DECISIONLIFT_PROJECT_ROOT"])
def test_misconfigured_node_scratch_never_touches_protected_storage(tmp_path, monkeypatch, protected):
    setup(tmp_path, monkeypatch)
    blocked = tmp_path / "forbidden"
    monkeypatch.setenv(protected, str(blocked))
    monkeypatch.setenv("VSC_SCRATCH_NODE", str(blocked / "node"))
    own = cache.create()
    assert own.parent == tmp_path / "gpfs"
    assert not blocked.exists()
    cache.cleanup(own)
    monkeypatch.setenv("VSC_SCRATCH_GPFS1", str(blocked))
    with pytest.raises(ValueError, match="native scratch"):
        cache.create()


def test_second_container_inherits_overrides_after_first_image_consumes_them(tmp_path, monkeypatch):
    from decisionlift.platform.vsc.control_runtime import child_environment

    setup(tmp_path, monkeypatch)
    leaf = cache.create()
    private = ("XDG_CACHE_HOME", "TRITON_HOME", "CUDA_CACHE_PATH", "TRITON_CACHE_DIR",
               "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "PIP_CACHE_DIR",
               "MPLCONFIGDIR", "HF_MODULES_CACHE", "HF_XET_CACHE", "HF_DATASETS_CACHE",
               "PYTORCH_KERNEL_CACHE_PATH")
    weights = ("HF_HOME", "HF_HUB_CACHE", "TORCH_HOME", "TABPFN_MODEL_CACHE_DIR")
    monkeypatch.setenv("DECISIONLIFT_RUNTIME_CACHE", str(leaf))
    monkeypatch.setenv("DECISIONLIFT_IMAGE_ENVS", "/LOCAL_TYKKY_a/miniforge/envs")
    for key in (*private, *weights):
        monkeypatch.setenv(key, str((leaf if key in private else tmp_path) / key))
        monkeypatch.setenv("APPTAINERENV_" + key, "stale")
    env = child_environment()
    assert env["APPTAINERENV_CONDA_ENVS_PATH"] == "/LOCAL_TYKKY_a/miniforge/envs"
    assert all(env["APPTAINERENV_" + k] == env[k] for k in (*private, *weights))
    # A predictor may run inside the controller before it starts a second child.
    # Model files persist, but transfer chunks must remain in this job's cache.
    from decisionlift.evaluations.common import predictors

    monkeypatch.setattr(predictors, "verify_runtime", lambda settings: None)
    monkeypatch.setattr(predictors.paths, "checkpoints_dir", lambda *parts: tmp_path.joinpath("models", *parts))
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(key, "1")
    predictors.estimator_factory("linear", None, {}, allow_model_runs=True)
    env = child_environment()
    assert env["HF_XET_CACHE"] == env["APPTAINERENV_HF_XET_CACHE"] == str(leaf / "HF_XET_CACHE")
    assert env["HF_HUB_CACHE"] == str(tmp_path / "models" / "huggingface" / "hub")

    monkeypatch.setenv("CUDA_CACHE_PATH", str(tmp_path / "other"))
    with pytest.raises(ValueError, match="CUDA_CACHE_PATH escaped"):
        child_environment()
    cache.cleanup(leaf)
    with pytest.raises(ValueError, match="Missing private cache"):
        child_environment()
