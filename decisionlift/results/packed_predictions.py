"""Immutable label-free Parquet members in one SQLite file per evaluation/component/dataset.

A member is the exact byte stream scored and exchanged. The database is a transport and
storage layer only. It never contains the training records or outcomes of the private store.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from decisionlift.results import prediction_index

NAME = "predictions.sqlite3"
TABLE = ("CREATE TABLE IF NOT EXISTS folds (member TEXT PRIMARY KEY NOT NULL, "
         "sha256 TEXT NOT NULL, parquet BLOB NOT NULL)")
_MEMBER = re.compile(r"(?:[a-z0-9][a-z0-9_.=+-]*|~[a-z2-7]+)/[A-Za-z0-9][A-Za-z0-9_.=+-]*/fold_(?:0|[1-9][0-9]*)\.parquet")


def _member(key):
    if not isinstance(key, str) or ".." in key or not _MEMBER.fullmatch(key):
        raise ValueError(f"Invalid prediction member {key!r}")
    return key


@contextmanager
def _connect(db, *, write=False):
    if db.is_symlink():
        raise ValueError(f"Unexpected linked prediction database: {db}")
    mode = "rwc" if write else "ro"
    try:
        with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode={mode}", uri=True, timeout=120)) as conn:
            conn.execute("PRAGMA trusted_schema=OFF")
            if write:
                conn.execute("PRAGMA journal_mode=DELETE")
                conn.execute("PRAGMA synchronous=FULL")
            with conn:
                yield conn
    except sqlite3.Error as exc:
        raise ValueError(f"Cannot access prediction database {db}: {exc}") from exc


def members(db: Path):
    with _connect(db) as conn:
        return [db.parent / _member(key) for key, in conn.execute("SELECT member FROM folds")]


def get(path: Path, *, resuming=False) -> bytes | None:
    entry = get_with_checksum(path, resuming=resuming)
    return None if entry is None else entry[0]


def get_with_checksum(path: Path, *, resuming=False) -> tuple[bytes, str] | None:
    """Return the member bytes and their verified SHA-256 from the same SQLite row."""
    if len(path.parents) < 3:
        return None
    cell = path.parents[2]
    db = cell / NAME
    key = path.relative_to(cell).as_posix()
    # Legacy loose artifacts can use names outside the packed alphabet.
    if not _MEMBER.fullmatch(key):
        return None
    entry = prediction_index.get(cell, key)
    if entry is not None and path.exists():
        raise ValueError(f"Duplicate loose and indexed prediction: {path}")
    if not db.is_file():
        return entry
    # Only a writer under the cell lock can recover a hot rollback journal or an
    # interrupted first insertion. A normal reader never initializes a missing table.
    with _connect(db, write=resuming) as conn:
        if resuming and conn.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone() is None:
            return entry
        row = conn.execute("SELECT sha256, parquet FROM folds WHERE member=?", (_member(key),)).fetchone()
    if row is None:
        return entry
    if entry is not None:
        raise ValueError(f"Duplicate packed and indexed prediction: {path}")
    checksum, data = row
    if not isinstance(data, bytes) or hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"Packed prediction checksum differs: {path}")
    if path.exists():
        raise ValueError(f"Duplicate loose and packed prediction: {path}")
    return data, checksum


def put(path: Path, data: bytes):
    """Insert under the caller's cell lock. A retry is compared before this point."""
    put_many([(path, data)])


def put_many(entries):
    """Commit a bounded set of verified bytes in one cell, atomically."""
    rows = []
    cell = None
    for path, data in entries:
        if cell is None:
            cell = path.parents[2]
        if path.parents[2] != cell:
            raise ValueError("Prediction batch spans several cells")
        name = _member(path.relative_to(cell).as_posix())
        if prediction_index.get(cell, name) is not None:
            raise FileExistsError(f"Already sealed: {path}")
        rows.append((name, hashlib.sha256(data).hexdigest(), data))
    if rows:
        cell.mkdir(parents=True, exist_ok=True)
        with _connect(cell / NAME, write=True) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(TABLE)
            conn.executemany("INSERT INTO folds VALUES (?,?,?)", rows)
