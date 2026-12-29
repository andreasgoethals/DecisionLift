"""An extension has its own full-panel and exact per-wave approval."""
from types import SimpleNamespace

import pytest

from decisionlift.core.utils.serialization import file_sha256, write_json
from deployments.adapters.vsc import extension_features as ext


def test_pilot_rejects_over_budget_panel_before_first_evaluation(tmp_path, monkeypatch):
    client = SimpleNamespace(panel={k: {"input_set_id": k + "1"} for k in ("a", "b")}, counts=None)
    called = []
    monkeypatch.setattr(ext.paths, "dataset_question_path", lambda name: name)
    monkeypatch.setattr(ext, "pilot_numbers", lambda *args, input_set_id: called.append(input_set_id) or {0})
    with pytest.raises(ValueError, match="pilot budget"):
        ext.pilot(client, tmp_path / "pilot", maximum=1)
    assert called == ["a1", "b1"] and not (tmp_path / "pilot").exists()


def test_native_extension_requires_a_verified_complete_panel(tmp_path):
    model = SimpleNamespace(implementation="1", name="candidate")
    counter = SimpleNamespace(identity={"counter_id": "counter"}, limit=256)
    table = dict(dataset_id="test", unique_inputs=2, overflow_unique_inputs=0, total_input_tokens=20)
    audit = dict(provider=model.name, implementation=model.implementation, counter_id="counter",
                 status="counted_all_inputs", exact_token_counts=True, overflow_unique_inputs=0,
                 complete_publisher_prompt_included=True, rows_removed=0, unique_inputs=2,
                 datasets=[table], context_limit=256, total_input_tokens=20)
    panel = ext.check_audit(model, counter, audit)
    assert panel == {"test": table}
    for change in (dict(context_limit=1), dict(total_input_tokens=0), dict(overflow_unique_inputs=1), dict(datasets=[table] * 2),
                   dict(rows_removed=1), dict(implementation="2"), dict(unique_inputs=1)):
        with pytest.raises(ValueError):
            ext.check_audit(model, counter, {**audit, **change})
    proof = tmp_path / "pilot.json"
    write_json(proof, {"result": "checked"})
    expected = ext.identity({"provider": "candidate"}, "tokens", panel)
    review = dict(**expected, stage="before_extraction", accepted=True, reviewed_by="reviewer",
                  quota_verified=True, backup_verified=True, throughput_reviewed=True,
                  robustness_reviewed=True, admitted_datasets=["test"], limit_requests=2,
                  evidence=[{"path": str(proof), "sha256": file_sha256(proof)}])
    receipt = tmp_path / "review.json"
    write_json(receipt, review)
    assert ext._approval(receipt, expected, "test") == review
    with pytest.raises(ValueError, match="wave"):
        ext._approval(receipt, expected, "other")
    with pytest.raises(ValueError, match="does not match"):
        ext._approval(receipt, {**expected, "settings_sha256": "stale"}, "test")
    write_json(receipt, {**review, "backup_verified": False})
    with pytest.raises(ValueError, match="backup"):
        ext._approval(receipt, expected, "test")
    write_json(proof, {"result": "changed"})
    with pytest.raises(ValueError, match="evidence"):
        ext._approval(receipt, expected, "test")


def test_native_checkpoint_fails_on_extra_or_modified_files(tmp_path):
    root = tmp_path.resolve() / "revision"
    weights = root / "weights"
    weights.mkdir(parents=True)
    file = weights / "model.safetensors"
    file.write_bytes(b"synthetic")
    s = file.stat()
    manifest = root / "complete.json"
    write_json(manifest, dict(model="model", revision="revision", files={
        "weights/model.safetensors": {"sha256": file_sha256(file), "signature": [s.st_ino, s.st_size, s.st_ctime_ns, s.st_mtime_ns]},
    }))
    checksum = file_sha256(manifest)
    model = SimpleNamespace(model="model", revision="revision")
    ext.verify_checkpoint(root, model, checksum)
    model.checkpoint_settings = {"weights_sha256": "0" * 64}
    with pytest.raises(ValueError, match="pinned weight"):
        ext.verify_checkpoint(root, model, checksum)
    model.checkpoint_settings = {"weights_sha256": file_sha256(file)}
    ext.verify_checkpoint(root, model, checksum)
    file.write_bytes(b"different length")
    with pytest.raises(ValueError, match="Unverified"):
        ext.verify_checkpoint(root, model, checksum)
    (weights / "extra").write_bytes(b"")
    with pytest.raises(ValueError, match="Unexpected"):
        ext.verify_checkpoint(root, model, checksum)


@pytest.mark.parametrize("interrupt", [False, True])
def test_wave_resume_and_cpu_views_share_only_verified_calls(isolated_output, monkeypatch, interrupt):
    import json
    import sqlite3
    from contextlib import closing
    from pathlib import Path

    from decisionlift.core.utils.config import load_yaml
    from decisionlift.core.utils.serialization import digest
    from decisionlift.features.questions.provider import QUESTION_ID
    from decisionlift.features.questions.question_bank import (
        build_question_bank,
        save_question_bank,
    )
    from decisionlift.features.stores.features import load_block
    from decisionlift.features.stores.inputs import prepare_dataset_inputs
    from decisionlift.platform.vsc.gpu_contracts import synthetic_datasets

    dataset = next(synthetic_datasets())
    key = dataset.metadata.dataset_id
    monkeypatch.setattr(ext.paths, "on_cluster", lambda: False)
    monkeypatch.setattr(ext.paths, "require_project_output", lambda path: path)
    monkeypatch.setattr("decisionlift.features.stores.features.load_catalog", lambda: {"datasets": [{"id": key}]})
    monkeypatch.setattr(ext.registry, "load_dataset", lambda *a, **k: dataset)
    monkeypatch.setattr("decisionlift.evaluations.common.study_export.require_export_allocation", lambda label: None)
    monkeypatch.setenv("SLURM_JOB_ID", "test")
    bank = build_question_bank([dataset.metadata], load_yaml("question_design"))
    save_question_bank(bank)
    record = prepare_dataset_inputs(dataset, bank, variant="accepted")
    record["input_file_sha256"] = file_sha256(Path(record["path"]))
    settings = dict(provider="cloudflare", model="pinned-model", version="pinned-revision",
                    template_version="test", api_mapping_version="cloudflare-self-hosted-v1",
                    request_configuration={"implementation": "example"})
    count = isolated_output / "tokens.sqlite3"
    with closing(sqlite3.connect(count)) as ledger, ledger:
        ledger.execute("create table identity(id integer, recipe_json text)")
        ledger.execute("insert into identity values(1, '{}')")
        ledger.execute("create table counts(dataset_id text,input_no integer,input_tokens integer)")
        ledger.executemany("insert into counts values(?,?,?)",
                           [(key, n, 8) for n, _ in ext._records(record, settings)])
    record["total_input_tokens"] = 8 * record["unique_inputs"]
    audit = dict(audit_id=digest({}), provider="cloudflare", implementation="example",
                 datasets=[record], counts_database=str(count),
                 database_sha256=file_sha256(count))
    panel = {key: record}
    identity = ext.identity(settings, audit["audit_id"], panel)
    review = isolated_output / "review.json"
    write_json(review, dict(**identity, stage=ext.STAGE, accepted=True, reviewed_by="test",
                            evidence=[dict(path=str(count), sha256=file_sha256(count))],
                            quota_verified=True, backup_verified=True, throughput_reviewed=True,
                            robustness_reviewed=True, admitted_datasets=[key], limit_requests=record["unique_inputs"]))

    def evaluate(batch):
        return [dict(provider=settings["provider"], model=settings["model"], version=settings["version"],
                     settings_sha256=digest(settings), usage={"input_tokens": 8},
                     answers={QUESTION_ID: {"type": "noul", "noul": 0.7}}) for _ in batch]

    worker = SimpleNamespace(settings=settings, panel=panel, audit_id=audit["audit_id"], load_seconds=2,
                             evaluate_many=evaluate)
    dest = isolated_output / "new"
    wrong = isolated_output / "wrong.json"

    write_json(wrong, {**json.loads(review.read_bytes()), "limit_requests": 0})
    with pytest.raises(ValueError, match="request limit"):
        ext.extract(worker, key, wrong, dest)
    for change in ({"admitted_datasets": key}, {"limit_requests": True}):
        write_json(wrong, {**json.loads(review.read_bytes()), **change})
        with pytest.raises(ValueError):
            ext.extract(worker, key, wrong, dest)
    assert not dest.exists()
    path = dest / identity["settings_sha256"] / (key + ".sqlite3")
    with ext.file_lock(path.with_suffix(".extraction.lock"), timeout=0), pytest.raises(TimeoutError):
        ext.extract(worker, key, review, dest)
    assert not path.exists()
    opens = []
    original = ext.ResponseCache._open

    def counted(cache):
        opens.append(cache.path)
        return original(cache)

    monkeypatch.setattr(ext.ResponseCache, "_open", counted)
    if interrupt:
        original_requests = ext._verified_requests

        def stop_after_two(*args, **kwargs):
            stream = original_requests(*args, **kwargs)
            yield next(stream)
            yield next(stream)
            raise RuntimeError("allocation ended")

        with monkeypatch.context() as patch:
            patch.setattr(ext, "_verified_requests", stop_after_two)
            with pytest.raises(RuntimeError, match="allocation ended"):
                ext.extract(worker, key, review, dest)
        assert not path.with_suffix(".json").exists()
        assert path.with_suffix(".attempts.json").exists()
        monkeypatch.setenv("SLURM_JOB_ID", "second")
        opens.clear()
    saved = ext.extract(worker, key, review, dest)
    assert saved["completed"] == record["unique_inputs"] - (2 if interrupt else 0)
    assert saved["reused"] == (2 if interrupt else 0)
    assert [row["job_id"] for row in saved["allocations"]] == (["test", "second"] if interrupt else ["test"])
    assert not path.with_suffix(".attempts.json").exists()
    assert len(opens) == 2  # initialization and one serial session, independent of the dataset size
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT COUNT(*) FROM response_settings").fetchone() == (1,)
        assert db.execute("SELECT COUNT(*) FROM responses").fetchone() == (record["unique_inputs"],)
    worker.evaluate_many = lambda _: pytest.fail("A saved answer was requested again")
    assert ext.extract(worker, key, review, dest)["reused"] == record["unique_inputs"]
    plugin = SimpleNamespace(family="local_candidate", name="cloudflare", model="pinned-model",
                             revision="pinned-revision", implementation="different")
    monkeypatch.setattr(ext.registry, "decision_model", lambda _: plugin)
    with pytest.raises(ValueError, match="qualified candidate"):
        ext.publish_views(dest, review, audit, key)
    plugin.implementation = "example"
    result = dest / identity["settings_sha256"] / (key + ".json")
    assert json.loads(result.read_bytes()) == saved
    with closing(sqlite3.connect(count)) as ledger, pytest.raises(ValueError, match="another audit"):
        ext._check_token_ledger(ledger, "mismatched")
    monkeypatch.setattr(ext.paths, "logs_dir", lambda *_: pytest.fail("No study logs for detached runs"))
    with ext.file_lock(path.with_suffix(".extraction.lock"), timeout=0), pytest.raises(TimeoutError):
        ext.publish_views(dest, review, audit, key)
    receipt = ext.publish_views(dest, review, audit, key)
    assert receipt["tokens"] == record["total_input_tokens"]
    for view, artifact in receipt["views"].items():
        block = load_block(dest / identity["settings_sha256"] / (key + ".sqlite3"), artifact)
        assert block.manifest["identity"]["representation"] == view
        assert len(block.values) == len(dataset.frame)


def test_sglang_cannot_borrow_another_jobs_server(monkeypatch):
    from pathlib import Path

    import psutil

    monkeypatch.setenv("SLURM_JOB_ID", "25")
    monkeypatch.delenv("DECISIONLIFT_SGLANG_PID", raising=False)
    with pytest.raises(RuntimeError, match="PID"):
        ext._sglang_owner()
    monkeypatch.setenv("DECISIONLIFT_SGLANG_PID", "127")
    cgroups = {"self": "0::/slurm/job_25/step_batch", "127": "0::/slurm/job_255/step_batch"}
    monkeypatch.setattr(Path, "read_text", lambda p: cgroups[p.parent.name])
    listeners = [SimpleNamespace(status=psutil.CONN_LISTEN, laddr=("127.0.0.1", 30000))]
    server = SimpleNamespace(pid=127, net_connections=lambda kind: listeners,
                             is_running=lambda: True, status=lambda: psutil.STATUS_RUNNING)
    monkeypatch.setattr(psutil, "Process", lambda pid: server)
    with pytest.raises(RuntimeError, match="Slurm job"):
        ext._sglang_owner()
    cgroups["127"] = cgroups["self"]
    assert ext._sglang_owner() is server
    listeners.clear()
    with pytest.raises(RuntimeError, match="does not own"):
        ext._sglang_owner()

    def dies_after_call(value):
        server.is_running = lambda: False
        return value

    guarded = ext._guard_server(dies_after_call, server)
    with pytest.raises(RuntimeError, match="exited"):
        guarded(1)
    with pytest.raises(RuntimeError, match="exited"):
        guarded(2)
