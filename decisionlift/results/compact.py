"""Transport a single suite in a small number of Hub files.

The local and review format remains one JSON document per measurement.
Parquet stores the *original* UTF-8 bytes as text. Re-serialising a parsed
document would invalidate the checksums in sources.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from decisionlift.results import artifacts, summaries

MEASUREMENTS = "measurements.parquet"
_COLUMNS = ("evaluation", "component", "dataset", "record_json")
_SCHEMA = pa.schema([(k, pa.string()) for k in _COLUMNS])
TABLE_FILES = ("sources.json", artifacts.MANIFEST,
               *(f"{name}.{suffix}" for name in summaries.TABLES for suffix in ("csv", "parquet")))


def _records(bundle: Path):
    inventory = json.loads((bundle / "summaries" / "sources.json").read_bytes())["record_sha256"]
    for key, sha in sorted(inventory.items()):
        path = artifacts.relative_member(bundle / "records", key)
        raw = path.read_bytes()
        if artifacts.sha256_bytes(raw) != sha:
            raise ValueError(f"{key} changed during staging")
        yield dict(zip(_COLUMNS, (*key[:-5].split("/"), raw.decode("utf-8")), strict=True))


def pack(bundle: Path, root: Path) -> str:
    """Build the intermediate snapshot. Point Hub viewers at the final paths."""
    from itertools import batched
    from shutil import copyfile

    from decisionlift.results.hub_layout import PATHS

    if (bundle / artifacts.BUNDLE_ARTIFACTS).exists():
        raise ValueError("A compact release is limited to measurement records, tables and the index")
    root.mkdir()
    with pq.ParquetWriter(root / MEASUREMENTS, _SCHEMA, compression="zstd") as writer:
        for batch in batched(_records(bundle), 256):
            writer.write_table(pa.Table.from_pylist(list(batch), schema=_SCHEMA))
    # Do a full hash round trip against the transient staging copy.
    _unpack_records(root / MEASUREMENTS, bundle / "records", bundle / "summaries", compare=True)
    for name in TABLE_FILES:
        copyfile(bundle / "summaries" / name, root / name)
    index = bundle / "response-index.json"
    if index.exists():
        copyfile(index, root / index.name)
    sections = ["---", "tags:", "- benchmark", "- tabular", "configs:"]
    for name in ("leaderboard", *[n for n in summaries.TABLES if n != "leaderboard"], "measurements"):
        if pq.read_metadata(root / f"{name}.parquet").num_rows:
            sections.append(f"- config_name: {name}")
            if name == "leaderboard":
                sections.append("  default: true")
            path = PATHS[name + ".parquet"]
            sections.extend(("  data_files:", "  - split: results", f"    path: {path}"))
    if sections[-1] == "configs:":
        sections.pop()
    return "\n".join([*sections, "---", ""])


def _unpack_records(source: Path, records: Path, tables: Path, *, compare=False):
    expected = json.loads((tables / "sources.json").read_bytes())["record_sha256"]
    with pq.ParquetFile(source) as parquet:
        if (parquet.schema_arrow != _SCHEMA or not isinstance(expected, dict)
                or parquet.metadata.num_rows != len(expected)):
            raise ValueError("Unexpected measurement schema or count")
        for batch in parquet.iter_batches(batch_size=128):
            for row in batch.to_pylist():
                if not all(isinstance(value, str) for value in row.values()):
                    raise ValueError("Missing measurement field")
                from decisionlift.results.schema import score_part

                parts = [score_part(row[k]) for k in ("evaluation", "component", "dataset")]
                key = "/".join(parts) + ".json"
                raw = row["record_json"].encode("utf-8")
                if artifacts.sha256_bytes(raw) != expected.pop(key, None):
                    raise ValueError(f"Unlisted, duplicate or changed measurement {key}")
                path = artifacts.relative_member(records, key)
                if compare:
                    if path.read_bytes() != raw:
                        raise ValueError(f"Measurement changed during staging: {key}")
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as out:
                        out.write(raw)
    if expected:
        raise ValueError("Measurements missing from compact release")


def restore(root: Path, suite: str, *, records: bool):
    """Expand only requested members in the fresh snapshot directory before normal verification."""
    bundle = artifacts.relative_member(root, suite)
    if bundle.exists():
        raise ValueError("Compact and expanded layouts cannot be mixed in one snapshot")
    folder = bundle / "summaries"
    folder.mkdir(parents=True)
    for name in TABLE_FILES:
        source = artifacts.relative_member(root, name)
        if not source.is_file():
            raise ValueError(f"Missing compact summary file {name}")
        source.rename(folder / name)
    if artifacts.verify_manifest(folder):
        raise ValueError("Summary verification failed in the compact release")
    if records:
        index = artifacts.relative_member(root, "response-index.json")
        if index.is_file():
            index.rename(bundle / index.name)
        _unpack_records(artifacts.relative_member(root, MEASUREMENTS), bundle / "records", folder)
