"""Synthetic paid-response identities; no live calls, weights or real cache mutations."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pandas as pd
import pytest

from decisionlift.core.utils.serialization import canonical_json, digest, file_sha256
from decisionlift.features.questions.requests import IntendedRequest
from decisionlift.features.stores.cache import ResponseCache
from decisionlift.features.stores.features import FeatureBlock, load_block, save_block
from decisionlift.features.stores.merge import merge_cache, snapshot


def request(provider="jev", text="same", dataset="fixture", row="csv:0"):
    settings = {
        "provider": provider,
        "model": "jev-1.14.0",
        "version": "1.14.0",
        "api_mapping_version": "typesafe-systemone-v1",
        "request_configuration": {},
    }
    return IntendedRequest(
        canonical_json(
            {
                "state": {"text": {"t": text}},
                "question": {"kind": "binary_probability", "text": "Is the text positive?"},
            }
        ),
        canonical_json(settings),
        canonical_json({"dataset_id": dataset, "row_id": row}),
    )


def response(value=0.7):
    return {"model": "jev-1.14.0", "answers": {"semantic": {"type": "noul", "noul": value}}}


def test_serial_session_commits_each_answer_and_rolls_back_only_the_failed_batch(tmp_path, monkeypatch):
    cache = ResponseCache(tmp_path / "session.sqlite3", "fixture")
    first = request()
    second = request(text="new")
    opens = []
    original = cache._open

    def counted():
        opens.append(1)
        return original()

    monkeypatch.setattr(cache, "_open", counted)
    with pytest.raises(RuntimeError, match="interrupted"), cache.serial_session() as stream:
        assert stream.get(first) is None
        stream.put(first, response())
        # A separate reader sees the committed answer before the session ends.
        reader = ResponseCache(cache.path, "fixture")
        assert reader.get(first) == response()
        with pytest.raises(ValueError, match="replace"):
            stream.put_many([(second, response()), (first, response(.2))])
        assert reader.get(second) is None
        with pytest.raises(RuntimeError, match="nest"), stream.serial_session():
            pytest.fail("Nested sessions must fail")
        stream.put(second, response(.4))
        raise RuntimeError("interrupted")
    assert len(opens) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        stream.get(first)
    assert cache.get(first) == response()
    assert cache.get(second) == response(.4)


def test_threaded_session_reuses_one_connection_without_mixing_transactions(tmp_path):
    cache = ResponseCache(tmp_path / "shared.sqlite3", "fixture")
    barrier = Barrier(8)
    with cache.threaded_session() as stream:
        def transact(index):
            if index < barrier.parties:
                barrier.wait(timeout=10)
            valid, rolled_back = request(text=str(index)), request(text=f"failed {index}")
            stream.put(valid, response())
            with pytest.raises(ValueError, match="replace"):
                stream.put_many([(rolled_back, response()), (valid, response(.2))])
            with stream._connect() as db:
                assert db.in_transaction is False
                return id(db)

        with ThreadPoolExecutor(max_workers=8) as pool:
            handles = set(pool.map(transact, range(24)))
        assert len(handles) == 1
        with pytest.raises(RuntimeError, match="nest"), stream.threaded_session():
            pytest.fail("Nested sessions must fail")
        with stream._connect() as db:
            with pytest.raises(RuntimeError, match="nest"), stream._connect():
                pytest.fail("Nested transactions must fail")
            assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        # Published before the session closes, including under contention.
        for index in range(24):
            assert cache.get(request(text=str(index))) == response()
            assert cache.get(request(text=f"failed {index}")) is None

    with pytest.raises(sqlite3.ProgrammingError):
        stream.get(request(text="0"))


def test_failed_attempts_merge_once_without_creating_responses(tmp_path):
    remote = ResponseCache(tmp_path / "remote.sqlite3", "fixture")
    req = request()
    remote.record_failure(req, ValueError("not retained"))
    target = tmp_path / "local.sqlite3"
    assert merge_cache(remote.path, target)["failures_added"] == 1
    assert merge_cache(remote.path, target)["failures_added"] == 0
    local = ResponseCache(target, "fixture")
    assert local.failure_count(req) == 1
    assert local.get(req, kind="verified_response") is None


def cache(path, req=None, value=0.7):
    store = ResponseCache(path, "fixture")
    store.put(req or request(), response(value), kind="verified_response")
    return store


def feature(store, provider="jev"):
    req = request(provider)
    store.put(req, response(), kind="verified_response")
    identity = {
        "dataset_id": "fixture",
        "provider": provider,
        "representation": "joint",
        "data_identity": "data",
        "model": "pinned",
        "version": "one",
    }
    values = pd.DataFrame(
        {"row_id": ["csv:0", "csv:1"], f"{provider}__all_text__p_positive": [0.7, float("nan")]}
    )
    refs = pd.DataFrame(
        {
            "row_id": ["csv:0", "csv:1"],
            "group": ["all_text"] * 2,
            "request_key": [req.cache_key, None],
            "status": ["verified_response", "missing_text"],
        }
    )
    manifest = {
        "identity": identity,
        "artifact_id": digest(identity),
        "status": "complete",
        "namespace": "verified_response",
        "row_count": 2,
        "row_ids_sha256": digest(values.row_id.tolist()),
        "feature_columns": list(values.columns[1:]),
        "text_columns": ["t"],
        "response_store": str(store.path),
    }
    save_block(FeatureBlock(values, refs, manifest), store.path)
    return manifest["artifact_id"]


@pytest.mark.parametrize("layout", [None, "shared-settings", "shared-inputs"])
def test_save_block_publishes_to_another_store_with_escaped_path(tmp_path, monkeypatch, layout):
    from decisionlift.core.utils import paths

    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    source = cache(tmp_path / "source #1.sqlite3")
    artifact = feature(source)
    block = load_block(source.path, artifact)
    target = tmp_path / "target #2" / "fixture.sqlite3"
    target.parent.mkdir()
    if layout:
        from decisionlift.features.stores.compact import convert

        existing = cache(target)
        if layout == "shared-inputs":
            # The second conversion is only permitted if sharing actually saves space.
            for i in range(8):
                existing.put(request(f"p{i}", text="x" * 8192), response(), kind="verified_response")
        assert convert(target, apply=True)["layout"] == "shared-settings"
        if layout == "shared-inputs":
            assert convert(target, share_inputs=True, apply=True)["layout"] == layout
    save_block(FeatureBlock(block.values, block.requests, {**block.manifest, "response_store": str(source.path)}), target)
    published = load_block(target, artifact)
    assert published.values.equals(block.values) and published.requests.equals(block.requests)
    assert ResponseCache(target, "fixture").get(request(), kind="verified_response") == source.get(request(), kind="verified_response")


def test_union_providers_origins_artifacts_and_repeated_import(tmp_path, monkeypatch):
    from decisionlift.core.utils import paths

    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    local = cache(tmp_path / "local.sqlite3")
    local_id = feature(local)
    remote = cache(tmp_path / "remote.sqlite3", request("liquid"))
    remote_id = feature(remote, "liquid")
    remote.put(request(row="csv:99"), response(), kind="verified_response")
    before = file_sha256(remote.path)
    result = merge_cache(remote.path, local.path)
    assert result["responses_added"] == 1 and result["responses_reused"] == 1
    assert result["artifacts_added"] == 1 and result["origins_added"] == 2
    assert load_block(local.path, local_id).values.shape == (2, 2)
    assert load_block(local.path, remote_id).requests.iloc[1].status == "missing_text"
    assert file_sha256(remote.path) == before
    again = merge_cache(remote.path, local.path)
    assert again["responses_added"] == again["artifacts_added"] == again["origins_added"] == 0
    assert again["responses_reused"] == 2 and again["artifacts_reused"] == 1
    backup = load_block(__import__("pathlib").Path(result["backup"]), local_id)
    assert backup.values.equals(load_block(local.path, local_id).values)


@pytest.mark.parametrize("backup_destination", [True, False])
def test_conflict_rolls_back_new_responses_too(tmp_path, backup_destination):
    local = cache(tmp_path / "local.sqlite3")
    remote = cache(tmp_path / "remote.sqlite3", request(text="new"))
    remote.put(request(), response(0.2), kind="verified_response")
    with pytest.raises(ValueError, match="Conflicting"):
        merge_cache(remote.path, local.path, backup_destination=backup_destination)
    assert local.get(request(text="new"), kind="verified_response") is None
    assert local.get(request(), kind="verified_response") == response()
    assert (tmp_path / "merge_backups").exists() == backup_destination


def test_mirror_union_can_preserve_both_stores_without_extra_backups(tmp_path):
    local = cache(tmp_path / "local.sqlite3")
    remote = cache(tmp_path / "remote.sqlite3", request("intern"))
    before = file_sha256(remote.path)
    result = merge_cache(remote.path, local.path, backup_destination=False)
    assert result["responses_added"] == 1
    assert result["backup"] is None
    assert local.get(request(), kind="verified_response") == response()
    assert local.get(request("intern"), kind="verified_response") == response()
    assert file_sha256(remote.path) == before
    assert not (tmp_path / "merge_backups").exists()


def test_response_only_delta_never_indexes_the_destination_ledger(tmp_path, monkeypatch):
    from decisionlift.features.stores import merge

    local = cache(tmp_path / "local.sqlite3")
    delta = cache(tmp_path / "incoming.sqlite3", request("intern"))
    for store in (local, delta):
        with store._connect() as db:
            db.execute(merge.LEDGER_SQL)
    with local._connect() as db:
        db.execute("INSERT INTO imported_extraction_records VALUES (?, ?, ?, ?)",
                   ("a" * 64, "extraction_jobs", "job", '{"status":"completed"}'))
    monkeypatch.setattr(merge, "_prepare_ledger_index", lambda _: pytest.fail("unnecessary index"))
    counts = merge_cache(delta.path, local.path, deduplicate_ledger=True, backup_destination=False,
                         validate_destination=False, commit_unchanged=False)
    assert counts["responses_added"] == 1 and counts["ledger_records_added"] == 0


def test_mirror_ledger_reuses_unchanged_versions_across_snapshots_and_feedback(tmp_path):
    local = cache(tmp_path / "local.sqlite3")
    remote = cache(tmp_path / "remote.sqlite3", request("intern"))
    with remote._connect() as db:
        db.execute(
            "CREATE TABLE extraction_jobs (request_key TEXT PRIMARY KEY,status TEXT,cost REAL)"
        )
        db.execute("INSERT INTO extraction_jobs VALUES ('job','attempting',0.1)")
    first_hash = file_sha256(remote.path)
    options = {"backup_destination": False, "deduplicate_ledger": True}
    assert merge_cache(remote.path, local.path, **options)["ledger_records_added"] == 1
    remote.put(request("intern", text="new result"), response(), kind="verified_response")
    assert file_sha256(remote.path) != first_hash
    assert merge_cache(remote.path, local.path, **options)["ledger_records_added"] == 0
    with remote._connect() as db:
        db.execute("UPDATE extraction_jobs SET status='completed',cost=0.2")
    assert merge_cache(remote.path, local.path, **options)["ledger_records_added"] == 1
    with local._connect() as db:
        versions = db.execute(
            "SELECT snapshot_sha256,record_json FROM imported_extraction_records"
        ).fetchall()
        assert len(versions) == 2
        assert (
            first_hash,
            canonical_json({"request_key": "job", "status": "attempting", "cost": 0.1}),
        ) in versions
        assert {json.loads(v[1])["cost"] for v in versions} == {0.1, 0.2}
        assert (
            db.execute("SELECT name FROM sqlite_master WHERE name='mirror_ledger_seen'").fetchone()
            is None
        )
    # Returning the durable union to a working set must not multiply its history.
    merge_cache(local.path, remote.path, **options)
    assert merge_cache(remote.path, local.path, **options)["ledger_records_added"] == 0
    with local._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM imported_extraction_records").fetchone() == (2,)


@pytest.mark.parametrize("deduplicate_ledger", [False, True])
def test_conflicting_ledger_identity_rolls_back_other_imported_changes(
    tmp_path, deduplicate_ledger
):
    from decisionlift.features.stores.merge import LEDGER_SQL

    local = cache(tmp_path / "local.sqlite3")
    remote = cache(tmp_path / "remote.sqlite3", request(text="must roll back"))
    for store, status in ((local, "completed"), (remote, "failed")):
        with store._connect() as db:
            db.execute(LEDGER_SQL)
            db.execute(
                "INSERT INTO imported_extraction_records VALUES ('snapshot','extraction_jobs','job',?)",
                (canonical_json({"status": status}),),
            )
    with pytest.raises(ValueError, match="Conflicting imported extraction record"):
        merge_cache(
            remote.path, local.path, backup_destination=False, deduplicate_ledger=deduplicate_ledger
        )
    assert local.get(request(text="must roll back"), kind="verified_response") is None
    with local._connect() as db:
        assert json.loads(
            db.execute("SELECT record_json FROM imported_extraction_records").fetchone()[0]
        ) == {"status": "completed"}


@pytest.mark.parametrize("damage", ["identity", "request", "origin", "trigger"])
def test_corruption_refused_before_local_write(tmp_path, damage):
    local, remote = cache(tmp_path / "local.sqlite3"), cache(tmp_path / "remote.sqlite3")
    with remote._connect() as db:
        if damage == "identity":
            db.execute("UPDATE dataset_identity SET dataset_id='other'")
        elif damage == "request":
            db.execute("UPDATE responses SET request_key='bad'")
        elif damage == "origin":
            db.execute("UPDATE origins SET provenance_hash='bad'")
        else:
            db.execute(
                "CREATE TRIGGER bad AFTER INSERT ON responses BEGIN DELETE FROM origins; END"
            )
    before = file_sha256(local.path)
    with pytest.raises(ValueError):
        merge_cache(remote.path, local.path)
    assert file_sha256(local.path) == before


def test_snapshot_includes_committed_wal(tmp_path):
    source = tmp_path / "wal.sqlite3"
    with sqlite3.connect(source) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE example(value)")
        db.execute("INSERT INTO example VALUES (42)")
        db.commit()
        copied = snapshot(source, tmp_path / "snapshot.sqlite3")
        with sqlite3.connect(copied) as other:
            assert other.execute("SELECT value FROM example").fetchone() == (42,)


def test_reservations_archived_without_resetting_local_budget(tmp_path):
    local, remote = cache(tmp_path / "local.sqlite3"), cache(tmp_path / "remote.sqlite3")
    for store, amount in [(local, 10), (remote, 20)]:
        with store._connect() as db:
            db.execute(
                "CREATE TABLE extraction_policy (id INTEGER PRIMARY KEY, settings_json TEXT)"
            )
            db.execute(
                "INSERT INTO extraction_policy VALUES (1,?)", (json.dumps({"budget": amount}),)
            )
    result = merge_cache(remote.path, local.path)
    assert result["ledger_records_added"] == 1
    with local._connect() as db:
        assert (
            json.loads(db.execute("SELECT settings_json FROM extraction_policy").fetchone()[0])[
                "budget"
            ]
            == 10
        )
        archived = db.execute("SELECT record_json FROM imported_extraction_records").fetchone()[0]
        assert json.loads(json.loads(archived)["settings_json"])["budget"] == 20


def test_corrupt_feature_blob_and_valid_but_conflicting_features(tmp_path, monkeypatch):
    import hashlib
    import io

    from decisionlift.core.utils import paths

    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    local, remote = cache(tmp_path / "local.sqlite3"), cache(tmp_path / "remote.sqlite3")
    artifact = feature(local)
    feature(remote)
    original = load_block(remote.path, artifact)
    altered = original.values.copy()
    altered.iloc[0, 1] = 0.2
    buffer = io.BytesIO()
    altered.to_parquet(buffer, index=False)
    blob = buffer.getvalue()
    with remote._connect() as db:
        db.execute("UPDATE feature_artifacts SET features_parquet=?", (blob,))
    with pytest.raises(ValueError, match="checksum"):
        merge_cache(remote.path, local.path)
    manifest = original.manifest
    manifest["sha256"]["features.parquet"] = hashlib.sha256(blob).hexdigest()
    with remote._connect() as db:
        db.execute("UPDATE feature_artifacts SET manifest_json=?", (json.dumps(manifest),))
    remote.put(request(text="must roll back"), response(), kind="verified_response")
    with pytest.raises(ValueError, match="Conflicting feature"):
        merge_cache(remote.path, local.path)
    assert local.get(request(text="must roll back"), kind="verified_response") is None
    assert load_block(local.path, artifact).values.iloc[0, 1] == 0.7


def test_merge_on_vsc_requires_project_storage(isolated_output):
    from decisionlift.core.utils import paths

    remote = cache(paths.jev_cache_path() / "incoming.sqlite3")
    with pytest.raises(ValueError, match="PROJECT|project|DATA"):
        merge_cache(remote.path, paths.outputs_dir() / "wrong.sqlite3")
    result = merge_cache(remote.path, paths.dataset_cache_path("fixture"))
    assert result["responses_added"] == 1

def test_compact_round_trip_preserves_ids_and_supports_frozen_sql(tmp_path):
    from decisionlift.features.stores.compact import convert, packed
    from decisionlift.features.stores.merge import validate_cache
    from decisionlift.platform.vsc.scratch_capacity import provider_cache_bound
    from decisionlift.platform.vsc.scratch_stage import _provider_cache, _store_rowids

    store = cache(tmp_path / "fixture.sqlite3")
    store.record_failure(request(), RuntimeError())
    feature(store)
    with store._connect() as db:
        db.execute("UPDATE responses SET rowid=31")
        before = db.execute("SELECT rowid, * FROM responses").fetchall()
        before_features = db.execute("SELECT * FROM feature_artifacts").fetchall()
    assert convert(store.path)["status"] == "checked"
    assert convert(store.path, apply=True)["counts"]["responses"] == 1
    assert validate_cache(store.path) == "fixture"
    assert convert(store.path, apply=True)["status"].startswith("already")
    assert _store_rowids(store.path)["responses"] == 31
    store = ResponseCache(store.path, "fixture")
    assert store.get(request(), kind="verified_response") == response()
    assert store.failure_count(request()) == 1
    with store._connect() as db:
        assert packed(db)
        assert db.execute("SELECT * FROM responses").fetchall() == [before[0][1:]]
        assert db.execute("SELECT * FROM feature_artifacts").fetchall() == before_features
    flat = tmp_path / "other.sqlite3"
    added = cache(flat, request(text="a second row"))
    assert merge_cache(added.path, store.path)["responses_added"] == 1
    assert merge_cache(store.path, flat)["responses_added"] == 1
    store.put(request("other"), response(), kind="verified_response")
    with store._connect() as db:
        assert db.execute("SELECT count(*) FROM response_settings").fetchone()[0] == 2
    stage = tmp_path / "stage.sqlite3"
    _provider_cache(store.path, stage, "jev")
    assert stage.stat().st_size <= provider_cache_bound(store.path, "jev")
    with ResponseCache(stage)._connect() as db:
        assert db.execute("SELECT count(*) FROM responses").fetchone()[0] == 2
    assert convert(store.path, apply=True, expand=True)["counts"]["responses"] == 3
    with store._connect() as db:
        assert db.execute("SELECT rowid,* FROM responses WHERE rowid=31").fetchall() == before
    assert validate_cache(store.path) == "fixture"


def test_compact_preserves_noncontiguous_rowids_with_composite_integer_keys(tmp_path):
    from decisionlift.features.stores import compact

    store = cache(tmp_path / "fixture.sqlite3")
    with store._connect() as db:
        db.execute("CREATE TABLE extraction_recoveries (id INTEGER, name TEXT, PRIMARY KEY (id, name))")
        db.execute("INSERT INTO extraction_recoveries(rowid, id, name) VALUES (19,3,'retry')")
    compact.convert(store.path, apply=True)
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT rowid, * FROM extraction_recoveries").fetchall() == [(19, 3, "retry")]


def test_compact_failure_does_not_replace_cache(tmp_path, monkeypatch):
    from decisionlift.features.stores import compact

    store = cache(tmp_path / "fixture.sqlite3")
    original = file_sha256(store.path)
    copy = compact._copy_responses

    def corrupt(db):
        copy(db)
        db.execute("UPDATE response_records SET response_json='{}'")

    monkeypatch.setattr(compact, "_copy_responses", corrupt)
    with pytest.raises(ValueError, match="Changed row"):
        compact.convert(store.path, apply=True)
    assert file_sha256(store.path) == original
    assert not list(tmp_path.glob("*.compact"))


def test_compact_rejects_modified_view_or_trigger(tmp_path):
    from decisionlift.features.stores import compact
    from decisionlift.features.stores.merge import validate_cache

    store = cache(tmp_path / "fixture.sqlite3")
    compact.convert(store.path, apply=True)
    with store._connect() as db:
        db.execute("DROP TRIGGER response_append")
        db.execute("CREATE TRIGGER response_append INSTEAD OF INSERT ON responses BEGIN SELECT 1; END")
    with pytest.raises(ValueError, match="Unknown compact"):
        validate_cache(store.path)


def test_compact_scratch_isolated_round_trip_and_copy_failure(tmp_path, monkeypatch):
    from decisionlift.features.stores import compact

    store = cache(tmp_path / "fixture.sqlite3")
    scratch = tmp_path / "staging"
    scratch.mkdir()
    original_sha = file_sha256(store.path)
    verify = compact._copy_verified

    def incomplete(src, dst):
        verify(src, dst)
        raise OSError("copy failed after writing")

    monkeypatch.setattr(compact, "_copy_verified", incomplete)
    with pytest.raises(OSError, match="copy failed"):
        compact.convert(store.path, work_dir=scratch, apply=True)
    assert file_sha256(store.path) == original_sha
    assert not list(scratch.iterdir())
    monkeypatch.setattr(compact, "_copy_verified", verify)
    for expand in (False, True):
        converted = compact.convert(store.path, work_dir=scratch, apply=True, expand=expand)
        assert converted["counts"]["responses"] == 1
        assert ResponseCache(store.path, "fixture").get(request(), kind="verified_response") == response()
        assert not list(scratch.iterdir())


def test_shared_inputs_round_trip_and_provider_stage(tmp_path):
    from decisionlift.features.stores.compact import convert
    from decisionlift.features.stores.merge import validate_cache
    from decisionlift.platform.vsc.scratch_stage import _provider_cache, _store_rowids

    store = cache(tmp_path / "fixture.sqlite3")
    text = "é ß " * 480
    for i in range(72):
        store.put(request(f"provider_{i}", text=text), response(i / 100), kind="verified_response")
    feature(store)
    with store._connect() as db:
        db.execute("UPDATE responses SET rowid=500 WHERE rowid=4")
        before = db.execute("SELECT rowid, * FROM responses ORDER BY rowid").fetchall()
        features = db.execute("SELECT * FROM feature_artifacts").fetchall()
    convert(store.path, apply=True)
    old = file_sha256(store.path)
    result = convert(store.path, share_inputs=True, work_dir=tmp_path)
    assert result["after"] < result["before"] and file_sha256(store.path) == old
    assert convert(store.path, share_inputs=True, apply=True)["status"] == "applied"
    assert convert(store.path, share_inputs=True)["status"].startswith("already")
    assert validate_cache(store.path) == "fixture"
    assert _store_rowids(store.path)["responses"] == 500
    from study.notebook_evidence import pilot_decision_outputs

    assert pilot_decision_outputs(tmp_path).attrs["invalid_responses"] == len(before)
    store = ResponseCache(store.path, "fixture")
    store.put(request("other", text=text), response(.8), kind="verified_response")
    with store._connect() as db:
        assert db.execute("SELECT count(*) FROM response_payloads").fetchone()[0] == 2
        assert db.execute("SELECT * FROM feature_artifacts").fetchall() == features
    stage = tmp_path / "stage.sqlite3"
    _provider_cache(store.path, stage, "other")
    with ResponseCache(stage)._connect() as db:
        assert db.execute("SELECT count(*) FROM responses").fetchone()[0] == 1
    assert store.get(request("other", text=text), kind="verified_response") == response(.8)
    valid = request(text=text)
    payload = json.loads(valid.payload_json)
    payload["state"]["task"] = {"dataset": "fixture", "task_type": "binary_classification"}
    full = IntendedRequest(canonical_json(payload), valid.settings_json, valid.provenance_json)
    store.put(full, response(.75), kind="verified_response")
    pilot = pilot_decision_outputs(tmp_path)
    assert pilot["value"].tolist() == [.75]
    convert(store.path, share_inputs=False, apply=True)
    assert convert(store.path, share_inputs=True, apply=True)["layout"] == "shared-inputs"
    convert(store.path, expand=True, apply=True)
    with store._connect() as db:
        assert db.execute("SELECT rowid,* FROM responses WHERE rowid<=500 ORDER BY rowid").fetchall() == before
        assert db.execute("SELECT * FROM feature_artifacts").fetchall() == features


def test_repacking_rejects_large_or_corrupted_replacement(tmp_path, monkeypatch):
    from decisionlift.features.stores import compact

    store = cache(tmp_path / "fixture.sqlite3")
    compact.convert(store.path, apply=True)
    original = file_sha256(store.path)
    with pytest.raises(ValueError, match="do not shrink"):
        compact.convert(store.path, share_inputs=True, apply=True)
    original_copy = compact._repack

    def corrupt(db, **options):
        original_copy(db, **options)
        db.execute("UPDATE response_payloads SET payload_json='{}'")

    monkeypatch.setattr(compact, "_repack", corrupt)
    with pytest.raises(ValueError, match="Changed row"):
        compact.convert(store.path, share_inputs=True, apply=True)
    assert file_sha256(store.path) == original


def test_compact_dry_run_avoids_publication_and_keeps_notebook_access(tmp_path, monkeypatch):
    from decisionlift.features.stores import compact
    from study.notebook_evidence import pilot_decision_outputs

    store = cache(tmp_path / "fixture.sqlite3")
    compact.convert(store.path, apply=True)

    def unexpected_copy(*_):
        pytest.fail("A sizing trial must not publish the temporary database")

    monkeypatch.setattr(compact, "_copy_verified", unexpected_copy)
    before = file_sha256(store.path)
    result = compact.convert(store.path, work_dir=tmp_path, share_inputs=True)
    assert result["status"] == "checked" and file_sha256(store.path) == before
    # Deliberately malformed fixture has no task descriptor. The SQL reader
    # must count it as invalid rather than silently skipping the entire view.
    with store._connect() as db:
        db.execute("UPDATE response_records SET response_json='{}'")
    report = pilot_decision_outputs(tmp_path)
    assert report.empty and report.attrs["invalid_responses"] == 1


def test_a_corrupt_prior_backup_blocks_the_merge_and_preserves_every_source(tmp_path, monkeypatch):
    staging = tmp_path / "external"
    monkeypatch.setenv("DECISIONLIFT_RELEASE_STAGING", str(staging))
    local = cache(tmp_path / "local.sqlite3")
    sender = cache(tmp_path / "other.sqlite3", request("liquid"))
    backups = tmp_path / "backups"
    backups.mkdir()
    valid = snapshot(local.path, tmp_path / "verified.sqlite3")
    corrupt = backups / f"fixture_{file_sha256(valid)}.sqlite3"
    corrupt.write_bytes(b"truncated")
    original, incoming = file_sha256(local.path), file_sha256(sender.path)
    with pytest.raises(ValueError, match="conflicting cache backup"):
        merge_cache(sender.path, local.path, backup_dir=backups)
    assert (file_sha256(local.path), file_sha256(sender.path)) == (original, incoming)
    assert corrupt.read_bytes() == b"truncated" and not list(staging.iterdir())
