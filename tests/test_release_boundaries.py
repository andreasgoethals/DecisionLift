"""Regression checks at local/hosted, result and publication boundaries."""

import io
import json
import os
from types import SimpleNamespace
from urllib.error import HTTPError

import pandas as pd
import pytest

from decisionlift.core import credentials
from decisionlift.core.utils import files
from decisionlift.features import catalog
from decisionlift.features.extraction.extraction import AccountCreditError, RateGate
from decisionlift.models.decision.hosted import client
from decisionlift.models.predictors import checkpoint_paths
from decisionlift.results import artifacts, fetch


def test_partial_checkpoint_settings_do_not_drop_required_pins(monkeypatch):
    cfg = dict(base_model="base", base_model_revision="c" * 40, context_tokens=37)
    plugin = SimpleNamespace(access="open_weight", model="m", revision="a" * 40, checkpoint_settings=cfg)
    monkeypatch.setattr(catalog.registry, "decision_model", lambda _: plugin)
    assert catalog.checkpoint_settings("m") == dict(cfg, model="m", revision="a" * 40)
    cfg.update(base_model_revision="moving")
    with pytest.raises(ValueError, match="base_model_revision"):
        catalog.checkpoint_settings("m")


def test_no_ctime_cache_for_same_size_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(checkpoint_paths, "_CACHEABLE", False)
    path = tmp_path / "weights"
    path.write_bytes(b"old")
    old = path.stat()
    first = checkpoint_paths.verified_sha256(path)
    path.write_bytes(b"new")
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
    assert checkpoint_paths.verified_sha256(path) != first


def test_response_errors_close_stream_preserve_only_known_code(monkeypatch):
    secret = 'fixture"\\value'
    safe = credentials.redact(json.dumps({"value": secret}), secret)
    assert json.loads(safe)["value"] == credentials.REDACTED
    stream = io.BytesIO(b'{"error":{"code":"insufficient_quota"}}')

    def offline(*args, **kwargs):
        raise HTTPError("https://example.invalid", 429, "fixture", {}, stream)

    monkeypatch.setattr(client.urllib.request, "build_opener", lambda *a: SimpleNamespace(open=offline))
    status, headers, raw = client.UrllibHttp().request("POST", "https://example.invalid", {})
    assert stream.closed
    backend = SimpleNamespace(credit_codes={"insufficient_quota"}, credit_statuses={402})
    with pytest.raises(AccountCreditError) as caught:
        client.HostedClient.raise_for_status(backend, status, headers, raw)
    assert caught.value.code == "insufficient_quota"
    assert AccountCreditError(code="provider_text").code is None


def test_server_delay_extends_an_already_waiting_worker():
    now, sleeps = [0.0], []

    def wait(delay):
        assert not gate.lock.locked()
        now[0] += delay
        sleeps.append(delay)
        if len(sleeps) == 1:
            gate.defer(30)

    gate = RateGate(SimpleNamespace(requests_per_second=1), provider_enforced_tokens=True,
                    clock=lambda: now[0], sleep=wait)
    gate.acquire()
    gate.acquire()
    assert sleeps == [1, 30] and now[0] == 31


def test_incomplete_files_removed_but_complete_recovery_retained(monkeypatch, tmp_path):
    destination = tmp_path / "record"
    destination.write_text("original")
    with pytest.raises(RuntimeError), files.atomic_output(destination) as temp:
        temp.write_text("partial")
        raise RuntimeError("interrupted")
    assert not temp.exists() and destination.read_text() == "original"

    def blocked(*args):
        raise PermissionError("locked")

    monkeypatch.setattr(files, "atomic_replace", blocked)
    with pytest.raises(PermissionError), files.atomic_output(destination) as temp:
        temp.write_text("complete")
    assert destination.read_text() == "original" and temp.read_text() == "complete"


def test_summary_manifest_follows_payload_even_on_first_install(tmp_path, monkeypatch):
    bundle = tmp_path / "toy"
    folder = bundle / "summaries"
    folder.mkdir(parents=True)
    (folder / "MANIFEST.json").write_text("{}")
    (folder / "table.csv").write_text("a\n")
    order = []
    replace = files.atomic_replace

    def track(src, dest):
        order.append(dest.name)
        replace(src, dest)

    monkeypatch.setattr(files, "atomic_replace", track)
    assert fetch.install(bundle, "toy", tmp_path / "release") == 2
    assert order == ["table.csv", "MANIFEST.json"]


def test_release_refuses_hidden_index_column():
    identity = dict(include_non_text_features=False, dataset_id="d", version="a", provider="p",
                    representation="joint")
    features = pd.DataFrame(dict(row_id=["1"], p=[.75]), index=pd.Index(["private"], name="source_text"))
    with pytest.raises(ValueError, match="physical columns"):
        artifacts._portable_response(dict(identity=identity, feature_columns=["p"], status="complete"),
                                     {"features.parquet": features.to_parquet(index=True)},
                                     dict(dataset="d", revisions={"p": "a"}))


@pytest.mark.parametrize("packed", [False, True])
def test_identical_replay_preserves_first_execution_without_relaxing_immutability(tmp_path, packed):
    with pytest.raises(ValueError, match="one-to-one"):
        artifacts.prediction_frame([], [[.5, .5]], task_type="binary_classification")
    frame = artifacts.prediction_frame([1], [[.500004, .5]], task_type="binary_classification")
    kwargs = dict(evaluation="B1", component="m", component_kind="decision", dataset="d", arm="both",
                  predictor="lr", fold=0, task_type="binary_classification",
                  class_order=["no", "yes"], positive_class="yes", exist_ok=True, packed=packed)
    run = dict(producer_commit="a" * 40, producer_dirty=False, job_id="100", wall_seconds=4.2)
    extra = dict(execution=run, fold_recipe_id="b" * 64)
    path = artifacts.write_predictions(tmp_path, frame, extra=extra, **kwargs)
    before = artifacts.prediction_bytes(path)
    run.update(job_id="101", wall_seconds=6.9)
    artifacts.write_predictions(tmp_path, frame, extra=extra, **kwargs)
    assert before == artifacts.prediction_bytes(path)
    assert artifacts.read_predictions(path)[1]["execution"]["job_id"] == "100"
    for change in (dict(producer_dirty=True), dict(producer_commit="c" * 40)):
        with pytest.raises(FileExistsError):
            artifacts.write_predictions(tmp_path, frame, extra=dict(extra, execution=dict(run, **change)), **kwargs)
    with pytest.raises(FileExistsError):
        artifacts.write_predictions(tmp_path, frame.assign(p_c000=.4, p_c001=.6), extra=extra, **kwargs)
