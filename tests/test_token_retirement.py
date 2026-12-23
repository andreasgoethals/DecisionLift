"""Token partitions can retire only once every byte and count survives independently."""

import json
import sqlite3
from contextlib import closing

import pytest

from decisionlift.core.utils.serialization import canonical_json, digest, file_sha256, write_json
from decisionlift.platform.vsc import token_retirement as retirement


def _merge(tmp_path, *, sequences=False):
    recipe = {"counter": {"audit_sequence_limit": 6}} if sequences else {}
    audit = digest(recipe)
    parent = tmp_path / "audit"
    shards, receipts = parent / "shards", tmp_path / "metadata" / "token_shards"
    shards.mkdir(parents=True)
    receipts.mkdir(parents=True)
    merged = parent / f"model_{audit}.sqlite3"
    for idx in [-1, *range(10)]:
        path = merged if idx == -1 else shards / f"{merged.stem}_part{idx:02d}of10.sqlite3"
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
                CREATE TABLE identity(id INTEGER PRIMARY KEY, recipe_json TEXT);
                INSERT INTO identity VALUES (1, '{}');
                CREATE TABLE counts(dataset_id TEXT, input_no INTEGER, payload_sha256 TEXT, input_tokens INTEGER,
                                    PRIMARY KEY(dataset_id, input_no));
                CREATE TABLE prepared_tokens(payload_sha256 TEXT PRIMARY KEY, prepared_sha256 TEXT, content BLOB);
                INSERT INTO prepared_tokens VALUES ('key','sha',x'0102');
            """)
            db.execute("UPDATE identity SET recipe_json=?", (canonical_json(recipe),))
            if sequences:
                db.execute("CREATE TABLE sequence_overflows(dataset_id TEXT, input_no INTEGER, longest INTEGER,"
                           " PRIMARY KEY(dataset_id, input_no))")
                if idx in (-1, 2):
                    db.execute("INSERT INTO sequence_overflows VALUES ('test', 2, 7)")
            for i in range(10) if idx == -1 else [idx]:
                db.execute("INSERT INTO counts VALUES ('test', ?, 'key', 8)", (i,))
            if idx >= 0:
                db.execute("CREATE TABLE partition(id INTEGER PRIMARY KEY, part INTEGER, total INTEGER)")
                db.execute("INSERT INTO partition VALUES (1, ?, 10)", (idx,))
        if idx >= 0:
            write_json(receipts / (path.stem + ".json"),
                       dict(database_sha256=file_sha256(path), index=idx, shards=10, audit_id=audit,
                            status="partition_complete_requires_merge"))
    write_json(receipts.parent / f"tokens_model_{audit[:12]}.json",
               dict(status="counted_all_inputs", provider="model", audit_id=audit, unique_inputs=10))
    return merged, receipts, shards


def test_receipts_and_recovery_retained(tmp_path, monkeypatch):
    merged, receipts, shards = _merge(tmp_path)
    sha = file_sha256(merged)
    proof = retirement.inspect_group(merged, sha, receipts)
    assert len(proof["partitions"]) == 10
    before = sum(f.stat().st_size for f in shards.glob("*.sqlite3"))
    monkeypatch.setattr(retirement, "require_idle_vsc", lambda **kw: None)
    with pytest.raises(ValueError, match="verified preview"):
        retirement._retire(merged, sha, receipts, {})
    assert retirement._retire(merged, sha, receipts, proof) == before
    assert file_sha256(merged) == sha and not list(shards.glob("*.sqlite3"))
    assert not list(receipts.glob("*.json"))
    record = next((receipts.parent / "retired_partitions").glob("*.json"))
    assert json.loads(record.read_text()) == proof
    assert len(list(record.with_suffix("").glob("*.json"))) == 10
    from decisionlift.features.extraction import token_shards

    monkeypatch.setattr(token_shards, "receipt_path", lambda p: receipts / (p.stem + ".json"))
    seed = shards / proof["partitions"][0]["name"]
    with closing(sqlite3.connect(seed)) as db, db:
        db.execute("CREATE TABLE counts(dataset_id TEXT, input_no INTEGER, payload_sha256 TEXT, input_tokens INTEGER,"
                   " PRIMARY KEY(dataset_id, input_no))")
        token_shards.seed_existing(db, merged, {}, [{"unique_inputs": 10, "dataset_id": "test"}], 0, 10)
        assert db.execute("SELECT * FROM counts").fetchall() == [("test", 0, "key", 8)]


@pytest.mark.parametrize("change", ["UPDATE counts SET input_tokens=1 WHERE input_no=9",
                                    "UPDATE prepared_tokens SET content=x'0103'"])
def test_any_unmerged_row_blocks_whole_group(tmp_path, change):
    merged, receipts, shards = _merge(tmp_path)
    with closing(sqlite3.connect(merged)) as db, db:
        db.execute(change)
    with pytest.raises(ValueError, match="Unmerged"):
        retirement.inspect_group(merged, file_sha256(merged), receipts)
    assert len(list(shards.glob("*.sqlite3"))) == 10


def test_sequence_exceptions_must_survive_retirement(tmp_path):
    merged, receipts, shards = _merge(tmp_path, sequences=True)
    proof = retirement.inspect_group(merged, file_sha256(merged), receipts)
    assert sum(p["sequence_overflows"] for p in proof["partitions"]) == 1
    with closing(sqlite3.connect(merged)) as db, db:
        db.execute("DELETE FROM sequence_overflows")
    with pytest.raises(ValueError, match="Unmerged sequence_overflows"):
        retirement.inspect_group(merged, file_sha256(merged), receipts)
    assert len(list(shards.glob("*.sqlite3"))) == 10


def test_recovery_and_quiescence_checks(tmp_path):
    merged, receipts, shards = _merge(tmp_path)
    with pytest.raises(ValueError, match="recovery"):
        retirement.inspect_group(merged, "0" * 64, receipts)
    part = next(shards.glob("*.sqlite3"))
    part.with_name(part.name + "-journal").touch()
    with pytest.raises(ValueError, match="Unstable"):
        retirement.inspect_group(merged, file_sha256(merged), receipts)
