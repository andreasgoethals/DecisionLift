"""Lossless physical storage for fold predictions.

A fold's row identifiers and labels are identical across most draws and models.
Intern their exact contiguous Parquet prefix within this database only. Never
rewrite Arrow values, re-encode Parquet or change the digest of a record.
"""

from __future__ import annotations

import hashlib
import struct

# Legacy rows start with PAR1. Size is the decompressed suffix length.
_HEADER = struct.Struct("<4s32sI")
_MAGIC = b"DLZ1"
_EMPTY = bytes(32)
_MAX = 512 << 20


def _prefix(data):
    import pyarrow as pa
    import pyarrow.parquet as pq

    meta = pq.ParquetFile(pa.BufferReader(data)).metadata
    if meta.num_row_groups != 1 or meta.num_columns < 3:
        return b""
    group = meta.row_group(0)
    if [group.column(i).path_in_schema for i in range(2)] != ["row_id", "y_true"]:
        return b""
    col = group.column(1)
    start = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
    end = start + col.total_compressed_size
    return data[:end] if 4096 <= end < len(data) else b""


def prepare(data, *, outer):
    """Parse and compress outside the shared writer lock. No database access."""
    if len(data) < 8192 or len(data) > _MAX or not data.startswith(b"PAR1"):
        return data, None
    import pyarrow as pa

    prefix = _prefix(data) if outer else b""
    raw = memoryview(data)[len(prefix):]
    compressed = pa.compress(raw, codec="zstd", asbytes=True)
    if not prefix and len(compressed) + _HEADER.size >= len(data):
        return data, None
    key = hashlib.sha256(prefix).digest() if prefix else _EMPTY
    return _HEADER.pack(_MAGIC, key, len(raw)) + compressed, (key, prefix) if prefix else None


def store(db, prepared):
    """Intern the prefix inside the same transaction as the referencing record."""
    data, entry = prepared
    if entry is not None:
        key, prefix = entry
        db.execute("CREATE TABLE IF NOT EXISTS parquet_prefixes "
                   "(sha256 BLOB PRIMARY KEY, prefix BLOB NOT NULL) WITHOUT ROWID")
        # A conflicting prefix is evidence of damage. Never reference it in a new fold.
        saved = db.execute("SELECT prefix FROM parquet_prefixes WHERE sha256=?", (key,)).fetchone()
        if saved is None:
            db.execute("INSERT INTO parquet_prefixes VALUES (?,?)", (key, prefix))
        elif saved[0] != prefix:
            raise ValueError("Conflicting Parquet prefix")
    return data


def unpack(db, blob):
    """Return original bytes. The caller also checks the record's full SHA-256."""
    if not isinstance(blob, bytes):
        raise ValueError("Invalid prediction payload")
    if not blob.startswith(_MAGIC):
        return blob
    import pyarrow as pa

    if len(blob) <= _HEADER.size:
        raise ValueError("Truncated prediction payload")
    _, key, size = _HEADER.unpack_from(blob)
    prefix = b""
    if key != _EMPTY:
        row = db.execute("SELECT prefix FROM parquet_prefixes WHERE sha256=?", (key,)).fetchone()
        if not row or hashlib.sha256(row[0]).digest() != key:
            raise ValueError("Missing or corrupt Parquet prefix")
        prefix = row[0]
    if not 0 < size <= _MAX - len(prefix):
        raise ValueError("Invalid prediction payload length")
    try:
        data = pa.decompress(memoryview(blob)[_HEADER.size:], size, codec="zstd", asbytes=True)
    except (ValueError, OSError) as exc:
        raise ValueError("Corrupt prediction payload") from exc
    return prefix + data


def checked(db, body, blob):
    data = unpack(db, blob)
    if hashlib.sha256(data).hexdigest() != body["predictions"]["sha256"]:
        raise ValueError("Corrupt prediction payload")
    return data
