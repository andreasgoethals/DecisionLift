"""Page layout for exact token audits. Retain the original token streams and keys."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

PAGE_SIZE = 65536
_ORDER = {"identity": "id", "counts": "dataset_id,input_no", "prepared_tokens": "payload_sha256"}


def configure(db, prepared):
    # WITHOUT ROWID sends most token entries to overflow pages at SQLite's 4 KiB
    # default. Set this before the first CREATE. Existing stores are never rewritten.
    if prepared and not db.execute("PRAGMA page_count").fetchone()[0]:
        db.execute(f"PRAGMA page_size={PAGE_SIZE}")


def _closed(path):
    if (path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1
            or any(Path(str(path) + end).exists() for end in ("-wal", "-shm", "-journal"))):
        raise ValueError(f"Expected an idle, unlinked audit database: {path}")
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def _open(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA cache_size=-65536")
    return closing(db)


def fingerprint(path):
    """Fingerprint every field in primary-key order, independent of SQLite page placement."""
    path = Path(path)
    before = _closed(path)
    with _open(path) as db:
        db.execute("BEGIN")
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("Corrupt token audit")
        schema = db.execute(
            "SELECT type,name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        order_by = dict(_ORDER)
        if any(name == "dataset_summaries" for _, name, _ in schema):
            order_by["dataset_summaries"] = "dataset_id"
        if any(name == "sequence_overflows" for _, name, _ in schema):
            order_by["sequence_overflows"] = "dataset_id,input_no"
        if ({name for kind, name, _ in schema if kind == "table"} != set(order_by)
                or any(kind not in {"index", "table"} for kind, _, _ in schema)):
            raise ValueError("Expected a complete prepared-token store")
        h = hashlib.sha256(repr(schema).encode())
        counts = {}
        for table, order in order_by.items():
            n = 0
            h.update(table.encode())
            for row in db.execute(f"SELECT * FROM {table} ORDER BY {order}"):
                for value in row:
                    if isinstance(value, bytes):
                        h.update(b"b")
                        raw = value
                    elif isinstance(value, str):
                        h.update(b"s")
                        raw = value.encode()
                    elif isinstance(value, int):
                        h.update(b"i")
                        raw = str(value).encode()
                    else:
                        raise ValueError("Unexpected token field type")
                    h.update(len(raw).to_bytes(8, "big"))
                    h.update(raw)
                n += 1
            counts[table] = n
        if counts["identity"] != 1 or not counts["counts"] or not counts["prepared_tokens"]:
            raise ValueError("Empty or ambiguous token store")
    if _closed(path) != before:
        raise ValueError("Token store changed during verification")
    return {"sha256": h.hexdigest(), "rows": counts}


def stage(source, destination):
    """Build and prove a new file under an external maintenance lock. Never switch live data."""
    source, destination = Path(source), Path(destination)
    before = _closed(source)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    with _open(source) as db:
        if db.execute("PRAGMA journal_mode").fetchone() != ("delete",):
            raise ValueError("Unexpected SQLite journal mode")
        db.execute(f"PRAGMA page_size={PAGE_SIZE}")
        db.execute("VACUUM INTO ?", (str(destination),))
    with _open(destination) as db:
        if db.execute("PRAGMA page_size").fetchone()[0] != PAGE_SIZE:
            raise ValueError("Token page-size migration was not applied")
    proof = fingerprint(source)
    if fingerprint(destination) != proof or _closed(source) != before:
        raise ValueError("Token audit changed during compaction")
    return {**proof, "before": before[2], "after": destination.stat().st_size}
