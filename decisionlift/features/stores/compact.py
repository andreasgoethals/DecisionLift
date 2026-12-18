"""Lossless physical layout for durable response caches.

The six response columns are an SQL interface. Repeated, byte-identical settings
live once per dataset. All reads and appends work in ordinary SQLite, without
loading extensions or decoding results in a Python loop. Scratch deltas retain
their flat append-only tables and high-water marks.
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
AUX = {"dataset_identity", "origins", "failures", "feature_artifacts", "imported_extraction_records",
       "extraction_policy", "extraction_policy_history", "extraction_jobs", "extraction_recoveries"}


def packed(db, schema="main"):
    """Accept only the exact, known schema. Never run arbitrary incoming triggers."""
    if schema not in {"main", "upstream", "src", "old"}:
        raise ValueError("Unexpected SQLite database")
    found = dict(db.execute(
        f"SELECT name,sql FROM {schema}.sqlite_master WHERE name IN (?,?,?,?)", tuple(DDL)
    ))
    if found.keys() <= {"responses"} and not found.get("responses", "").upper().startswith("CREATE VIEW"):
        return False
    if found != DDL:
        raise ValueError("Unknown compact response schema")
    return True


def check_tables(db, schema="main"):
    compact = packed(db, schema)
    tables = set()
    for kind, name in db.execute(
        f"SELECT type,name FROM {schema}.sqlite_master WHERE name NOT LIKE 'sqlite_%'"
    ):
        if compact and name in DDL:
            continue
        if kind != "table" or name not in AUX | {"responses"}:
            raise ValueError("Unknown cache schema; refusing automatic merge")
        tables.add(name)
    if compact:
        if db.execute(f"PRAGMA {schema}.foreign_key_check(response_records)").fetchone():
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


def _verify(db, tables, old_compact):
    if check_tables(db) != tables or packed(db) == old_compact:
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
        if table == "responses":
            # Never materialise the expanded view in temporary storage.
            flat, shared = ("main", "old") if old_compact else ("old", "main")
            neq = neq.replace('b."settings_json"', 's."settings_json"')
            query = (f"SELECT 1 FROM {flat}.responses a "
                     f"LEFT JOIN {shared}.response_records b ON b.sequence=a.rowid "
                     f"LEFT JOIN {shared}.response_settings s ON s.id=b.settings_id "
                     f"WHERE b.sequence IS NULL OR s.id IS NULL OR {neq} LIMIT 1")
        else:
            query = (f"SELECT 1 FROM old.{table} a LEFT JOIN main.{table} b ON a.rowid=b.rowid "
                     f"WHERE b.rowid IS NULL OR {neq} LIMIT 1")
        bad = db.execute(query).fetchone()
        if bad:
            raise ValueError(f"Changed row in {table}")
    return counts


def _build(source, dest, expand):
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
        if packed(db, "old") != expand:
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
        if expand:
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
        return _verify(db, tables, expand)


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


def _local_build(source, dest, expand, work_dir):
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
        counts = _build(local, compact, expand)
        _copy_verified(compact, dest)
        return counts


def convert(path, *, expand=False, apply=False, work_dir=None):
    """Atomic replacement under the extraction lock. Run between writing campaigns."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.suffix != ".sqlite3":
        raise ValueError("Select one regular .sqlite3 dataset cache")
    path = path.resolve()
    with file_lock(path.with_suffix(".extraction.lock"), timeout=30):
        original = _identity(path)
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=60)) as db:
            if packed(db) != expand:
                return {"dataset": path.stem, "status": "already in requested layout"}
            if db.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
                raise ValueError("Convert only closed rollback-journal caches")
        fd, name = tempfile.mkstemp(dir=path.parent, prefix="." + path.stem + ".", suffix=".compact")
        os.close(fd)
        staged = Path(name)
        try:
            counts = (_build(path, staged, expand) if work_dir is None else
                      _local_build(path, staged, expand, work_dir))
            size = staged.stat().st_size
            if _identity(path) != original:
                raise ValueError("Source changed during verification")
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
                    "layout": "flat" if expand else "shared-settings", "status": "applied" if apply else "checked"}
        finally:
            staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--work-dir", type=Path, help="Build and check on a temporary local volume first")
    parser.add_argument("--apply", action="store_true", help="Replace each verified store atomically")
    parser.add_argument("--expand", action="store_true", help="Rebuild the original six-column table")
    args = parser.parse_args()
    for path in args.paths:
        result = convert(path, expand=args.expand, apply=args.apply, work_dir=args.work_dir)
        print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
