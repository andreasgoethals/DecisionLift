"""Staging/identity contracts using tiny fake weights, without network or GPU imports."""

import json
import os
import sys
from types import SimpleNamespace

import pytest

from decisionlift.core.utils import paths
from decisionlift.features.extraction import checkpoints
from src.jev.tokenization import PINS


def test_staging_redirects_download_caches_and_detects_changed_weights(
    isolated_output, monkeypatch
):
    for name in ("HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE"):
        monkeypatch.setenv(name, "must-be-replaced")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with monkeypatch.context() as tiny_snapshot:
        tiny_snapshot.setattr(checkpoints, "reference_manifest", lambda *_: None)
        _stage_synthetic_liquid(monkeypatch)
    marker = checkpoints.checkpoint_path("liquid") / "_JEVPFN_CHECKPOINT.json"
    manifest = json.loads(marker.read_bytes())
    manifest["files"] = checkpoints.checkpoint_files(marker.parent)
    marker.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="independently verified"):
        checkpoints.verify_checkpoint("liquid")


def test_staging_keeps_absolute_transfer_cache(isolated_output, monkeypatch, tmp_path):
    private = tmp_path / "transfer"
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    for name in ("HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE"):
        monkeypatch.setenv(name, str(private))
    monkeypatch.setattr(checkpoints, "reference_manifest", lambda *_: None)
    _stage_synthetic_liquid(monkeypatch, xet=private)


def test_missing_audited_tokenizer_fails_before_download(isolated_output, monkeypatch):
    paths.tokenizer_dir("liquid").mkdir(parents=True)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(checkpoints, "stage_tokenizers", lambda _: None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        snapshot_download=lambda *a, **k: pytest.fail("downloaded before checking required files")))
    with pytest.raises(ValueError, match="missing audited files before checkpoint download"):
        checkpoints.stage("liquid")


def _stage_synthetic_liquid(monkeypatch, *, xet=None):
    assets = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    tokenizer = paths.tokenizer_dir("liquid")
    tokenizer.mkdir(parents=True)
    for name in assets:
        (tokenizer / name).write_text("tiny fixture", encoding="utf-8")
    monkeypatch.setattr(checkpoints, "stage_tokenizers", lambda providers: None)
    calls = []

    def download(repo, *, revision, local_dir, cache_dir):
        calls.append(repo)
        assert revision == PINS["liquid"]
        assert cache_dir == paths.checkpoints_dir("huggingface", "hub")
        assert os.environ["HF_HOME"] == str(paths.checkpoints_dir("huggingface"))
        assert os.environ["HF_HUB_CACHE"] == str(cache_dir)
        assert os.environ["HF_XET_CACHE"] == str(xet or paths.checkpoints_dir("huggingface", "xet"))
        local_dir.mkdir(parents=True)
        for name in assets:
            (local_dir / name).write_bytes((tokenizer / name).read_bytes())
        (local_dir / "model.safetensors").write_bytes(b"synthetic weights")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    checkpoints.stage("liquid")
    folder, identity = checkpoints.verify_checkpoint("liquid")
    assert len(calls) == 1 and len(identity) == 64
    inventory = checkpoints.inventory("liquid")
    assert inventory["retrieved_at"] and inventory["retrieved_at"].endswith("+00:00")
    assert inventory["pins"]["revision"] == PINS["liquid"]
    assert inventory["checkpoint_sha256"] == identity
    # Re-staging a verified checkpoint is a no-op: no second download that could add files.
    monkeypatch.setattr(checkpoints, "stage_tokenizers", lambda _: pytest.fail("Tokenizer restaged"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    checkpoints.stage("liquid")
    assert len(calls) == 1
    assert checkpoints.inventory("liquid")["retrievals"] == inventory["retrievals"]
    receipt, = checkpoints._receipts("liquid", identity).glob("*.json")
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="receipt"):
        checkpoints.inventory("liquid")
    (folder / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="immutable identity"):
        checkpoints.stage("liquid")
    with pytest.raises(ValueError, match="immutable identity"):
        checkpoints.verify_checkpoint("liquid")


def test_publisher_import_does_not_mutate_pinned_checkpoint(isolated_output, monkeypatch):
    from decisionlift.features.extraction.self_hosted import inference_environment
    from decisionlift.models.decision.runtimes.open import _module

    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    for name in ("HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                 "PYTHONDONTWRITEBYTECODE", "TORCH_HOME"):
        monkeypatch.setenv(name, os.environ.get(name, ""))
    folder = paths.checkpoints_dir("decision_models", "intern")
    tokenizer = paths.tokenizer_dir("intern")
    for directory in (folder, tokenizer):
        directory.mkdir(parents=True)
        (directory / "inference.py").write_text("ANSWER = 42\n", encoding="utf-8")
    before = checkpoints.checkpoint_files(folder)
    inference_environment()
    module = _module("intern", folder, "inference.py")
    assert module.ANSWER == 42
    assert not (folder / "__pycache__").exists()
    assert checkpoints.checkpoint_files(folder) == before

def test_adapter_staging_binds_the_base_and_reuses_original_manifests(isolated_output, monkeypatch, tmp_path):
    for name in ("HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE"):
        monkeypatch.setenv(name, "unused")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    pin = dict(model="tiny/adapter", revision="a" * 40, base_model="tiny/base", base_model_revision="b" * 40)
    monkeypatch.setattr(checkpoints, "checkpoint_settings", lambda _: pin)
    stub = SimpleNamespace(required_tokenizer_files=(), audit_runtime_assets=False)
    monkeypatch.setattr(checkpoints.registry, "decision_model", lambda _: stub)
    monkeypatch.setattr(checkpoints, "stage_tokenizers", lambda _: None)
    base = paths.checkpoints_dir("decision_models", "tiny_adapter_base")
    base.mkdir(parents=True)
    source = tmp_path / "hub"
    source.mkdir()
    # Pre-existing identical files also exercise Windows hosts without symlink privileges.
    for directory in (source, base):
        (directory / "weights").write_bytes(b"base")

    def download(repo, *, revision, cache_dir, local_dir=None):
        if repo == "tiny/base":
            assert revision == pin["base_model_revision"]
            return source
        assert repo == "tiny/adapter" and revision == pin["revision"]
        local_dir.mkdir(parents=True)
        (local_dir / "weights").write_bytes(b"adapter")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    checkpoints.stage("tiny_adapter")
    folder, _ = checkpoints.verify_checkpoint("tiny_adapter")
    marker = folder / "_JEVPFN_CHECKPOINT.json"
    manifest = json.loads(marker.read_bytes())
    assert manifest["base"]["model"] == pin["base_model"]
    assert checkpoints.inventory("tiny_adapter")["pins"] == pin
    manifest["base"]["model"] = "wrong/base"
    marker.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="base checkpoint"):
        checkpoints.verify_checkpoint("tiny_adapter")
    del manifest["base"]["model"]
    marker.write_text(json.dumps(manifest), encoding="utf-8")
    before = marker.read_bytes()
    monkeypatch.setattr(checkpoints, "_download", lambda *_: pytest.fail("Redundant download"))
    checkpoints.stage("tiny_adapter")
    assert marker.read_bytes() == before
    assert checkpoints.inventory("tiny_adapter")["retrieved_at"] is None
    manifest["base"]["revision"] = "c" * 40
    marker.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="base checkpoint"):
        checkpoints.verify_checkpoint("tiny_adapter")
    marker.write_bytes(before)
    (base / "weights").write_bytes(b"changed")
    with pytest.raises(ValueError, match="base checkpoint"):
        checkpoints.verify_checkpoint("tiny_adapter")
