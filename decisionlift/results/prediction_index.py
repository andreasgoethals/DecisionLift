"""An idle study can seal its label-free exports into one index per dataset.

Ordinary exchanges remain self-contained. On the machine holding the private
evaluation, a public Parquet often differs only by omitted columns and a new
footer. Keep the exact footer, a checked reference and the original SHA-256.
Fall back to the full member on *any* byte difference, including writer changes.
No paths, byte ranges or column names are taken from the index.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import zlib
from contextlib import closing
from pathlib import Path

from decisionlift.results import prediction_codec

_SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.=+-]*")
_PUBLIC = re.compile(r"prediction|p_c[0-9]{3,}")
_SUFFIX = ".folds.sqlite3"
TABLE = """CREATE TABLE exports (
    component TEXT NOT NULL, member TEXT NOT NULL, sha256 TEXT NOT NULL,
    record_id TEXT, content BLOB NOT NULL, PRIMARY KEY(component,member))"""


def _part(value):
    if not _SAFE.fullmatch(value) or ".." in value:
        raise ValueError(f"Invalid prediction index name {value!r}")
    return value


def dataset_index(phase_root, dataset):
    return phase_root / ("@" + _part(dataset) + _SUFFIX)


def location(cell):
    return dataset_index(cell.parent.parent, cell.name)


def _dataset(index):
    return _part(index.name.removeprefix("@").removesuffix(_SUFFIX))


def _read(path):
    if path.is_symlink() or path.is_junction() or not path.is_file():
        raise ValueError(f"Missing or linked prediction store: {path}")
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=60)
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("BEGIN")
    return closing(db)


def _metadata(data):
    import pyarrow as pa
    import pyarrow.parquet as pq

    return pq.ParquetFile(pa.BufferReader(data)).metadata


def project(data, footer):
    """Select only named label-free column chunks. Unknown encodings use full storage."""
    meta = _metadata(data)
    if meta.num_row_groups != 1:
        return None
    cols = meta.row_group(0)
    chunks = []
    for i in range(cols.num_columns):
        col = cols.column(i)
        if col.path_in_schema != "row_id" and not _PUBLIC.fullmatch(col.path_in_schema):
            continue
        if col.file_path:
            return None
        offset = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
        chunks.append(memoryview(data)[offset:offset + col.total_compressed_size])
    return b"".join([b"PAR1", *chunks, footer])


def encode(db, data, *, dataset, component, phase):
    """Return a reference only if actual reconstruction equals every original byte."""
    meta = _metadata(data)
    info = json.loads(meta.metadata[b"decisionlift"])
    if (info["component"], info["dataset"], info["evaluation"]) != (component, dataset, phase):
        raise ValueError("Prediction cell identity differs")
    if any(n != "row_id" and not _PUBLIC.fullmatch(n) for n in meta.schema.names):
        raise ValueError("Unexpected columns in label-free publication")
    fold = info.get("fold_recipe_id")
    row = db.execute("SELECT records FROM folds WHERE id=?", (fold,)).fetchone()
    if row:
        for ref in json.loads(row[0]):
            record = db.execute("SELECT body,predictions FROM records WHERE id=?", (ref["id"],)).fetchone()
            if record is None:
                raise ValueError("Missing linked evaluation record")
            body = json.loads(record[0])
            m = body["metadata"]
            if m["prediction_role"] != "outer_test":
                continue
            if (m["fold_recipe_id"], m["dataset_id"], m["outer_fold"]) != (fold, dataset, info["fold"]):
                raise ValueError("Prediction fold identity differs")
            private = prediction_codec.checked(db, body, record[1])
            footer = data[-(meta.serialized_size + 8):]
            if project(private, footer) == data:
                return ref["id"], zlib.compress(footer, 1)
    return None, data


def decode(db, row):
    checksum, key, content = row
    if key is None:
        data = content
    else:
        original = db.execute("SELECT body,predictions FROM records WHERE id=?", (key,)).fetchone()
        if original is None:
            raise ValueError("Missing prediction index source")
        body = json.loads(original[0])
        if body["metadata"]["prediction_role"] != "outer_test":
            raise ValueError("Expected outer test source")
        try:
            footer = zlib.decompress(content)
        except zlib.error as exc:
            raise ValueError("Damaged prediction footer") from exc
        data = project(prediction_codec.checked(db, body, original[1]), footer)
    if data is None or hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError("Sealed prediction checksum differs")
    return data, checksum


def get(cell, member):
    if len(cell.parents) < 4 or cell.parents[2].name != "predictions" or cell.parents[3].name != "results":
        return None
    index = location(cell)
    if not index.exists():
        return None
    with _read(index) as db:
        row = db.execute("SELECT sha256,record_id,content FROM exports WHERE component=? AND member=?",
                         (cell.parent.name, member)).fetchone()
    if row is None:
        return None
    if row[1] is None:
        return decode(None, row)
    private = cell.parents[3] / "evaluation" / (cell.name + ".sqlite3")
    for p in (private.parent, cell.parents[1], cell.parents[2]):
        if p.is_symlink() or p.is_junction():
            raise ValueError("Linked prediction index root")
    with _read(private) as source:
        return decode(source, row)


def members(root):
    """Logical descendants even when a sealed cell directory no longer exists."""
    from decisionlift.results.packed_predictions import _member

    root = Path(root)
    candidates = set(root.rglob("@*" + _SUFFIX))
    for parent in root.parents:
        if parent.name == "predictions" and parent.parent.name == "results":
            parts = root.relative_to(parent).parts
            if len(parts) >= 3:
                candidates.add(location(parent.joinpath(*parts[:3])))
            elif parts:
                candidates.update((parent / parts[0]).glob("@*" + _SUFFIX))
            break
    for index in sorted(candidates):
        if not index.exists():
            continue
        phase = index.parent
        dataset = _dataset(index)
        with _read(index) as db:
            query = "SELECT component,member FROM exports"
            parts = root.relative_to(phase).parts if root.is_relative_to(phase) else ()
            # A single-component export need not walk all other participants.
            rows = db.execute(query + " WHERE component=?", (parts[0],)) if parts else db.execute(query)
            for component, member in rows:
                path = phase / _part(component) / dataset / _member(member)
                if path.is_relative_to(root):
                    yield path
