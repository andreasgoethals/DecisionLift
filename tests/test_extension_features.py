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
    file = weights / "model.bin"
    file.write_bytes(b"synthetic")
    s = file.stat()
    manifest = root / "complete.json"
    write_json(manifest, dict(model="model", revision="revision", files={
        "weights/model.bin": {"signature": [s.st_ino, s.st_size, s.st_ctime_ns, s.st_mtime_ns]},
    }))
    checksum = file_sha256(manifest)
    model = SimpleNamespace(model="model", revision="revision")
    ext.verify_checkpoint(root, model, checksum)
    file.write_bytes(b"different length")
    with pytest.raises(ValueError, match="Unverified"):
        ext.verify_checkpoint(root, model, checksum)
    (weights / "extra").write_bytes(b"")
    with pytest.raises(ValueError, match="Unexpected"):
        ext.verify_checkpoint(root, model, checksum)


def test_wave_resume_and_cpu_views_share_only_verified_calls(isolated_output, monkeypatch):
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
    opens = []
    original = ext.ResponseCache._open

    def counted(cache):
        opens.append(cache.path)
        return original(cache)

    monkeypatch.setattr(ext.ResponseCache, "_open", counted)
    assert ext.extract(worker, key, review, dest)["completed"] == record["unique_inputs"]
    assert len(opens) == 2  # initialization and one serial session, independent of the dataset size
    worker.evaluate_many = lambda _: pytest.fail("A saved answer was requested again")
    assert ext.extract(worker, key, review, dest)["reused"] == record["unique_inputs"]
    plugin = SimpleNamespace(family="local_candidate", name="cloudflare", model="pinned-model",
                             revision="pinned-revision", implementation="different")
    monkeypatch.setattr(ext.registry, "decision_model", lambda _: plugin)
    with pytest.raises(ValueError, match="qualified candidate"):
        ext.publish_views(dest, review, audit, key)
    plugin.implementation = "example"
    result = dest / identity["settings_sha256"] / (key + ".json")
    assert json.loads(result.read_bytes())["completed"] == record["unique_inputs"]
    with closing(sqlite3.connect(count)) as ledger, pytest.raises(ValueError, match="another audit"):
        ext._check_token_ledger(ledger, "mismatched")
    monkeypatch.setattr(ext.paths, "logs_dir", lambda *_: pytest.fail("No study logs for detached runs"))
    receipt = ext.publish_views(dest, review, audit, key)
    assert receipt["tokens"] == record["total_input_tokens"]
    for view, artifact in receipt["views"].items():
        block = load_block(dest / identity["settings_sha256"] / (key + ".sqlite3"), artifact)
        assert block.manifest["identity"]["representation"] == view
        assert len(block.values) == len(dataset.frame)
