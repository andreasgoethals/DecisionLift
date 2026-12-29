"""Lossless physical layout for durable response caches.

The six response columns are an SQL interface. Repeated, byte-identical settings
live once per dataset. All reads and appends work in ordinary SQLite, without
loading extensions or decoding results in a Python loop. Scratch deltas retain
their flat append-only tables and high-water marks. Multi-provider caches can
also share byte-identical input strings. Only switch after all readers support it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import stat
import tempfile
from contextlib import closing
from pathlib import Path

from decisionlift.core.utils.files import staging_parent
from decisionlift.core.utils.locking import file_lock

FLAT = """CREATE TABLE responses (
    request_key TEXT NOT NULL, kind TEXT NOT NULL,
    payload_json TEXT NOT NULL, settings_json TEXT NOT NULL,
    response_json TEXT NOT NULL, created_at TEXT NOT NULL,
    PRIMARY KEY (request_key, kind))"""
DDL = {
    "response_settings": """CREATE TABLE response_settings (
    id INTEGER PRIMARY KEY, settings_json TEXT NOT NULL UNIQUE)""",
    "response_records": """CREATE TABLE response_records (
    sequence INTEGER PRIMARY KEY, request_key TEXT NOT NULL, kind TEXT NOT NULL,
    payload_json TEXT NOT NULL, settings_id INTEGER NOT NULL REFERENCES response_settings(id),
    response_json TEXT NOT NULL, created_at TEXT NOT NULL, UNIQUE(request_key,kind))""",
    "responses": """CREATE VIEW responses AS
    SELECT r.request_key,r.kind,r.payload_json,s.settings_json,r.response_json,r.created_at
    FROM response_records r JOIN response_settings s ON s.id=r.settings_id""",
    "response_append": """CREATE TRIGGER response_append INSTEAD OF INSERT ON responses BEGIN
    INSERT INTO response_settings(settings_json) SELECT NEW.settings_json
      WHERE NOT EXISTS (SELECT 1 FROM response_settings WHERE settings_json=NEW.settings_json);
    INSERT INTO response_records(request_key,kind,payload_json,settings_id,response_json,created_at)
      VALUES (NEW.request_key,NEW.kind,NEW.payload_json,
              (SELECT id FROM response_settings WHERE settings_json=NEW.settings_json),
              NEW.response_json,NEW.created_at);
    END""",
}
# A second physical layout for multi-provider caches. The logical response
# view and the sequence-bearing view used by the scratch mirror stay unchanged.
SHARED = {
    "response_settings": DDL["response_settings"],
    "response_payloads": """CREATE TABLE response_payloads (
    id INTEGER PRIMARY KEY, payload_json TEXT NOT NULL UNIQUE)""",
    "response_entries": """CREATE TABLE response_entries (
    sequence INTEGER PRIMARY KEY, request_key TEXT NOT NULL, kind TEXT NOT NULL,
    payload_id INTEGER NOT NULL REFERENCES response_payloads(id),
    settings_id INTEGER NOT NULL REFERENCES response_settings(id),
    response_json TEXT NOT NULL, created_at TEXT NOT NULL, UNIQUE(request_key,kind))""",
    "response_records": """CREATE VIEW response_records AS
    SELECT r.sequence,r.request_key,r.kind,p.payload_json,r.settings_id,r.response_json,r.created_at
    FROM response_entries r JOIN response_payloads p ON p.id=r.payload_id""",
    "responses": DDL["responses"],
    "response_append": """CREATE TRIGGER response_append INSTEAD OF INSERT ON responses BEGIN
    INSERT INTO response_settings(settings_json) SELECT NEW.settings_json
      WHERE NOT EXISTS (SELECT 1 FROM response_settings WHERE settings_json=NEW.settings_json);
    INSERT INTO response_payloads(payload_json) SELECT NEW.payload_json
      WHERE NOT EXISTS (SELECT 1 FROM response_payloads WHERE payload_json=NEW.payload_json);
    INSERT INTO response_entries(request_key,kind,payload_id,settings_id,response_json,created_at)
      VALUES (NEW.request_key,NEW.kind,
              (SELECT id FROM response_payloads WHERE payload_json=NEW.payload_json),
              (SELECT id FROM response_settings WHERE settings_json=NEW.settings_json),
              NEW.response_json,NEW.created_at);
    END""",
}
AUX = {"dataset_identity", "origins", "failures", "feature_artifacts", "imported_extraction_records",
       "extraction_policy", "extraction_policy_history", "extraction_jobs", "extraction_recoveries"}


def initialize_empty(db):
    """Use normalized settings for a new cache, without converting a resumed one."""
    db.execute("BEGIN IMMEDIATE")
    if not db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
        for sql in DDL.values():
            db.execute(sql)
    else:
        _verified_layout(db, "main")
    db.commit()


def _repack(db, *, share_inputs):
    """Reuse exact payload strings across providers. Preserve response sequences and settings IDs."""
    for sql in (SHARED if share_inputs else DDL).values():
        db.execute(sql)
    db.execute("INSERT INTO main.response_settings SELECT * FROM old.response_settings")
    if share_inputs:
        db.execute("INSERT OR IGNORE INTO main.response_payloads(payload_json) "
                   "SELECT payload_json FROM old.response_records")
        db.execute("INSERT INTO main.response_entries SELECT r.sequence,r.request_key,r.kind,p.id,"
                   "r.settings_id,r.response_json,r.created_at FROM old.response_records r "
                   "JOIN main.response_payloads p ON r.payload_json=p.payload_json")
    else:
        db.execute("INSERT INTO main.response_records SELECT * FROM old.response_records")


def _verified_layout(db, schema):
    """Return the exact physical DDL. Reject unrecognised tables, views or append triggers."""
    if schema not in {"main", "upstream", "src", "old"}:
        raise ValueError("Unexpected SQLite database")
    found = dict(db.execute(
        f"SELECT name,sql FROM {schema}.sqlite_master WHERE name IN (?,?,?,?,?,?)", tuple(SHARED)
    ))
    if found.keys() <= {"responses"} and not found.get("responses", "").upper().startswith("CREATE VIEW"):
        return None
    if found == DDL:
        return DDL
    if found == SHARED:
        return SHARED
    raise ValueError("Unknown compact response schema")


def packed(db, schema="main"):
    return _verified_layout(db, schema) is not None


def provider_keys(db, schema="main"):
    """SQL for request identities by provider, without reading shared payloads."""
    layout = _verified_layout(db, schema)
    if not layout:
        return (f"SELECT request_key,kind FROM {schema}.responses "
                "WHERE json_extract(settings_json,'$.provider')=?")
    physical = "response_entries" if layout is SHARED else "response_records"
    return (f"SELECT request_key,kind FROM {schema}.{physical} WHERE settings_id IN "
            f"(SELECT id FROM {schema}.response_settings WHERE json_extract(settings_json,'$.provider')=?)")


# Derived accounting acceleration only. Exclude it from archival copies.
# Accept the exact definitions used by the live writer, never arbitrary triggers.
ADMISSION = {
    "admission_balance": "CREATE TABLE admission_balance (id INTEGER PRIMARY KEY CHECK(id=1), "
                         "amount REAL NOT NULL)",
    **{f"admission_{event}": f"CREATE TRIGGER admission_{event} AFTER {event} ON extraction_jobs BEGIN "
       f"UPDATE admission_balance SET amount=amount+({delta}) WHERE id=1; END"
       for event, delta in (
           ("INSERT", "NEW.spent_usd + NEW.reserved_usd"),
           ("DELETE", "-OLD.spent_usd - OLD.reserved_usd"),
           ("UPDATE", "(NEW.spent_usd - OLD.spent_usd) + (NEW.reserved_usd - OLD.reserved_usd)"),
       )},
}


def check_tables(db, schema="main"):
    compact = _verified_layout(db, schema)
    tables = set()
    derived = {}
    for kind, name, ddl in db.execute(
        f"SELECT type,name,sql FROM {schema}.sqlite_master WHERE name NOT LIKE 'sqlite_%'"
    ):
        if name in ADMISSION:
            derived[name] = ddl
            continue
        if compact and name in compact:
            continue
        if kind != "table" or name not in AUX | {"responses"}:
            raise ValueError("Unknown cache schema; refusing automatic merge")
        tables.add(name)
    if derived and (derived != ADMISSION or "extraction_jobs" not in tables):
        raise ValueError("Unknown cache schema for admission accounting")
    if compact:
        physical = "response_entries" if compact is SHARED else "response_records"
        if db.execute(f"PRAGMA {schema}.foreign_key_check({physical})").fetchone():
            raise ValueError("Missing compact response settings")
        tables.add("responses")
    if not {"dataset_identity", "origins", "responses"} <= tables:
        raise ValueError("Incomplete cache schema")
    return tables


def _copy_responses(db):
    # Bounded batches avoid SQLite materialising the entire source in a temporary
    # table (which an INSERT ... SELECT into an INSTEAD OF trigger can do).
    known = {}
    cursor = db.execute("SELECT rowid,* FROM old.responses ORDER BY rowid")
    while batch := cursor.fetchmany(128):
        items = []
        for pos, key, kind, payload, settings, answer, created in batch:
            ref = known.get(settings)
            if ref is None:
                db.execute("INSERT OR IGNORE INTO response_settings(settings_json) VALUES (?)", (settings,))
                ref, = db.execute("SELECT id FROM response_settings WHERE settings_json=?", (settings,)).fetchone()
                if len(known) < 2048:
                    known[settings] = ref
            items.append((pos, key, kind, payload, ref, answer, created))
        db.executemany("INSERT INTO response_records VALUES (?,?,?,?,?,?,?)", items)


def _verify(db, tables, old_compact, *, repack=False):
    if check_tables(db) != tables or (not repack and packed(db) == old_compact):
        raise ValueError("Cache schema changed during conversion")
    if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise ValueError("Failed SQLite integrity check")
    counts = {}
    for table in sorted(tables):
        cols = [r[1] for r in db.execute(f"PRAGMA old.table_info({table})")]
        if not cols or any(not c.isidentifier() for c in cols):
            raise ValueError("Invalid column name")
        if cols != [r[1] for r in db.execute(f"PRAGMA main.table_info({table})")]:
            raise ValueError("Changed cache columns")
        counts[table] = db.execute(f"SELECT count(*) FROM old.{table}").fetchone()[0]
        if db.execute(f"SELECT count(*) FROM main.{table}").fetchone()[0] != counts[table]:
            raise ValueError(f"Different row counts in {table}")
        neq = " OR ".join(f'a."{c}" COLLATE BINARY IS NOT b."{c}"' for c in cols)
        # Compare actual stored fields, including every Parquet byte, at the same rowid.
        if table == "responses" and repack:
            mismatch = neq.replace('b."settings_json"', 'b."settings_id"').replace(
                'a."settings_json"', 'a."settings_id"')
            # Keep the payload view on the left so SQLite can stream the join.
            view, simple = ("main", "old") if _verified_layout(db, "main") is SHARED else ("old", "main")
            query = (f"SELECT 1 FROM {view}.response_records a LEFT JOIN {simple}.response_records b "
                     f"ON a.sequence=b.sequence WHERE b.sequence IS NULL OR {mismatch} LIMIT 1")
            # Settings links and contents are both evidence, even for an unused settings ID.
            for src, dst in (("old", "main"), ("main", "old")):
                if db.execute(f"SELECT * FROM {src}.response_settings EXCEPT "
                              f"SELECT * FROM {dst}.response_settings LIMIT 1").fetchone():
                    raise ValueError("Changed response settings")
        elif table == "responses":
            # Never materialise the expanded view in temporary storage.
            flat, shared = ("main", "old") if old_compact else ("old", "main")
            neq = neq.replace('a."settings_json"', 's."settings_json"')
            query = (f"SELECT 1 FROM {shared}.response_records a "
                     f"JOIN {shared}.response_settings s ON s.id=a.settings_id "
                     f"LEFT JOIN {flat}.responses b ON b.rowid=a.sequence "
                     f"WHERE b.rowid IS NULL OR {neq} LIMIT 1")
        else:
            query = (f"SELECT 1 FROM old.{table} a LEFT JOIN main.{table} b ON a.rowid=b.rowid "
                     f"WHERE b.rowid IS NULL OR {neq} LIMIT 1")
        bad = db.execute(query).fetchone()
        if bad:
            raise ValueError(f"Changed row in {table}")
    return counts


def _build(source, dest, expand, *, repack=False, share_inputs=False):
    with closing(sqlite3.connect(dest.as_uri(), timeout=60, uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA page_size=16384")
        db.execute("PRAGMA cache_size=-98304")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("ATTACH DATABASE ? AS old", (source.as_uri() + "?mode=ro",))
        db.execute("PRAGMA old.cache_size=-49152")
        db.execute("BEGIN")
        tables = check_tables(db, "old")
        if packed(db, "old") != (expand or repack):
            raise ValueError("Source layout changed")
        if db.execute("SELECT dataset_id FROM old.dataset_identity").fetchall() != [(source.stem,)]:
            raise ValueError("Dataset identity does not match the cache filename")
        for key in ("user_version", "application_id"):
            value = db.execute(f"PRAGMA old.{key}").fetchone()[0]
            db.execute(f"PRAGMA main.{key}={int(value)}")
        for table in sorted(tables - {"responses"}):
            sql, = db.execute("SELECT sql FROM old.sqlite_master WHERE name=?", (table,)).fetchone()
            if not sql.upper().startswith("CREATE TABLE "):
                raise ValueError("Unexpected cache object")
            db.execute(sql)
            db.execute(f"INSERT INTO main.{table} SELECT * FROM old.{table} ORDER BY rowid"
                       if any(c[2].upper() == "INTEGER" and c[5] for c in db.execute(f"PRAGMA old.table_info({table})"))
                       else f"INSERT INTO main.{table}(rowid,{_names(db,table)}) SELECT rowid,* FROM old.{table}")
        if repack:
            _repack(db, share_inputs=share_inputs)
        elif expand:
            db.execute(FLAT)
            db.execute("INSERT INTO main.responses(rowid,request_key,kind,payload_json,settings_json,"
                       "response_json,created_at) SELECT r.sequence,r.request_key,r.kind,r.payload_json,"
                       "s.settings_json,r.response_json,r.created_at FROM old.response_records r "
                       "JOIN old.response_settings s ON s.id=r.settings_id")
        else:
            for sql in DDL.values():
                db.execute(sql)
            _copy_responses(db)
        db.commit()
        db.execute("BEGIN")
        return _verify(db, tables, expand, repack=repack)


def _names(db, table):
    names = [c[1] for c in db.execute(f"PRAGMA old.table_info({table})")]
    if not names or any(not c.isidentifier() for c in names):
        raise ValueError("Invalid column name")
    return ",".join(f'"{c}"' for c in names)


def _identity(path):
    if any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
        raise ValueError("Active or uncheckpointed cache")
    s = path.stat()
    if s.st_nlink != 1:
        raise ValueError("Do not replace an aliased database")
    return s.st_size, s.st_mtime_ns, s.st_ino, s.st_ctime_ns


def _copy_verified(source, target):
    """Stream a closed staged file back to the durable volume and check every byte."""
    digest = hashlib.sha256()
    with source.open("rb") as src, target.open("wb") as dst:
        while chunk := src.read(4 * 1024**2):
            digest.update(chunk)
            dst.write(chunk)
        dst.flush()
        os.fsync(dst.fileno())
    reread = hashlib.sha256()
    with target.open("rb") as check:
        while chunk := check.read(4 * 1024**2):
            reread.update(chunk)
    if reread.digest() != digest.digest():
        raise ValueError("Staged copy digest differs from the verified cache")


def _local_build(source, dest, expand, work_dir, **options):
    """Use a private working directory for SQLite's random IO on a separate volume."""
    with tempfile.TemporaryDirectory(prefix="decisionlift-cache-", dir=work_dir) as work:
        scratch = Path(work).resolve()
        local = scratch / source.name
        compact = scratch / "rebuilt.sqlite"
        # SQLite's backup API takes a consistent snapshot. The caller also holds
        # the extraction lock and checks file identity before replacing the original.
        uri = source.as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as src, closing(sqlite3.connect(local)) as dst:
            src.backup(dst, pages=2048)
        counts = _build(local, compact, expand, **options)
        if dest is not None:
            _copy_verified(compact, dest)
        return counts, compact.stat().st_size


def convert(path, *, expand=False, apply=False, work_dir=None, share_inputs=None):
    """Atomic replacement under the extraction lock. Run between writing campaigns."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.suffix != ".sqlite3":
        raise ValueError("Select one regular .sqlite3 dataset cache")
    path = path.resolve()
    with file_lock(path.with_suffix(".extraction.lock"), timeout=30):
        original = _identity(path)
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=60)) as db:
            layout = _verified_layout(db, "main")
            repack = share_inputs is not None
            if repack and (expand or layout is None or type(share_inputs) is not bool):
                raise ValueError("Repacking requires a shared-settings cache and no expansion")
            already = layout is (SHARED if share_inputs else DDL) if repack else bool(layout) != expand
            if already:
                return {"dataset": path.stem, "status": "already in requested layout"}
            if db.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
                raise ValueError("Convert only closed rollback-journal caches")
        options = {"repack": True, "share_inputs": share_inputs} if repack else {}
        target_layout = "flat" if expand else "shared-inputs" if share_inputs else "shared-settings"
        if work_dir is not None and not apply:
            counts, size = _local_build(path, None, expand, work_dir, **options)
            if _identity(path) != original:
                raise ValueError("Source changed during verification")
            return {"dataset": path.stem, "before": original[0], "after": size, "counts": counts,
                    "layout": target_layout, "status": "checked"}
        fd, name = tempfile.mkstemp(dir=staging_parent(path.parent), prefix="." + path.stem + ".", suffix=".compact")
        os.close(fd)
        staged = Path(name)
        try:
            if work_dir is None:
                counts = _build(path, staged, expand, **options)
            else:
                counts, _ = _local_build(path, staged, expand, work_dir, **options)
            size = staged.stat().st_size
            if _identity(path) != original:
                raise ValueError("Source changed during verification")
            if apply and share_inputs and size >= original[0]:
                raise ValueError("Shared inputs do not shrink this cache. Original retained")
            if apply:
                mode = stat.S_IMODE(path.stat().st_mode)
                staged.chmod(mode)
                os.replace(staged, path)
                if os.name == "posix":
                    directory = os.open(path.parent, os.O_RDONLY)
                    try:
                        os.fsync(directory)
                    finally:
                        os.close(directory)
            return {"dataset": path.stem, "before": original[0], "after": size, "counts": counts,
                    "layout": target_layout,
                    "status": "applied" if apply else "checked"}
        finally:
            staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--work-dir", type=Path, help="Build and check on a temporary local volume first")
    parser.add_argument("--apply", action="store_true", help="Replace each verified store atomically")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--share-inputs", action="store_true", help="Share exact inputs across models after settings")
    layout.add_argument("--settings-only", action="store_true", help="Undo input sharing but keep shared settings")
    layout.add_argument("--expand", action="store_true", help="Rebuild the original six-column table")
    args = parser.parse_args()
    inputs = True if args.share_inputs else False if args.settings_only else None
    for path in args.paths:
        result = convert(path, expand=args.expand, apply=args.apply, work_dir=args.work_dir, share_inputs=inputs)
        print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
