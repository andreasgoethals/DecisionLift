"""Private, one-model handoff from the local extractor to a fresh compute workspace.

The pack holds native blocks and verified semantic hashes. Never copy a response cache, an API
credential, a spending ledger or a user-supplied SQLite database into a job.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from decisionlift.core.utils import paths
from decisionlift.core.utils.files import atomic_output, atomic_replace, staging_directory
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import canonical_json, digest, file_sha256
from decisionlift.features.stores.features import read_sql_block
from decisionlift.features.stores.portable_features import source_payload_hashes

_VIEWS = ("joint", "per_column")
_SCHEMA = "decisionlift.private-features/2"
_TABLE = ("CREATE TABLE feature_artifacts (artifact_id TEXT PRIMARY KEY, manifest_json TEXT NOT NULL,"
          " features_parquet BLOB NOT NULL, requests_parquet BLOB NOT NULL)")
_FILES = ("manifest.json", "features.parquet", "requests.parquet")


def _panel(plan):
    """The reviewed plan is supplied independently on both machines."""
    if (not isinstance(plan, dict) or set(plan) != {"provider", "model", "version", "datasets"}
            or not isinstance(plan["datasets"], dict) or not plan["datasets"]):
        raise ValueError("A single pinned release and its dataset panel are required")
    pin = {k: plan[k] for k in ("provider", "model", "version")}
    if not all(isinstance(s, str) and s.strip() for s in pin.values()):
        raise ValueError("Missing provider, model or version")
    datasets = plan["datasets"]
    if not all(isinstance(k, str) for k in datasets) or len({k.casefold() for k in datasets}) != len(datasets):
        raise ValueError("Ambiguous dataset names")
    for dataset, ids in datasets.items():
        if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", dataset)
                or not isinstance(ids, dict) or set(ids) != set(_VIEWS)
                or any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in ids.values())
                or len(set(ids.values())) != 2):
            raise ValueError("Expected distinct joint and per_column artifact pins for every dataset")
    return pin


def _check(db, key, dataset, view, pin, *, hashes=None, keys=None):
    block = read_sql_block(db, key)
    manifest = block.manifest
    if set(manifest) - {
        "identity", "artifact_id", "status", "namespace", "row_count", "row_ids_sha256",
        "feature_columns", "text_columns", "class_labels", "regression_index_to_direction",
        "created_at", "sha256",
    }:
        raise ValueError("Unexpected metadata in a portable feature block")
    identity = manifest["identity"]
    if (manifest["artifact_id"] != key or manifest.get("purpose") == "validation_only"
            or identity["dataset_id"] != dataset or identity["representation"] != view
            or any(identity[k] != v for k, v in pin.items())):
        raise ValueError("Block does not match the reviewed model or dataset")
    if hashes is not None:
        hashes.update(source_payload_hashes(db, block))
    if keys is not None:
        keys.update(block.requests.request_key.dropna().unique())
    return digest([
        {k: v for k, v in identity.items() if k != "representation"},
        manifest["row_ids_sha256"], manifest["text_columns"], manifest["class_labels"],
    ])


def _paths(plan):
    for dataset, ids in sorted(plan["datasets"].items()):
        for view in _VIEWS:
            yield dataset, view, ids[view], [f"{dataset}/{view}/{f}" for f in _FILES]


def pack(plan, source: Path, target: Path):
    """Export the two exact blocks per table under a read transaction. No model calls."""
    pin = _panel(plan)
    if target.suffix != ".zip":
        raise ValueError("Use a .zip destination")
    target.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(target.with_suffix(".lock")):
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        with atomic_output(target) as tmp, ZipFile(tmp, "w") as archive:
            archive.writestr(ZipInfo("release.json"), canonical_json([_SCHEMA, digest(plan)]))
            for dataset, ids in sorted(plan["datasets"].items()):
                src = source / f"{dataset}.sqlite3"
                if src.is_symlink() or not src.is_file():
                    raise ValueError("Expected a regular dataset store")
                with closing(sqlite3.connect(src.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
                    db.execute("BEGIN")
                    hashes = {}
                    recipes = {_check(db, ids[v], dataset, v, pin, hashes=hashes) for v in _VIEWS}
                    if len(recipes) != 1:
                        raise ValueError("The two feature views have conflicting identities")
                    # One 32-byte digest per distinct request in sorted key order.
                    # Never serialize raw prompts, provider metadata or replies.
                    archive.writestr(ZipInfo(f"{dataset}/payloads.sha256"),
                                     b"".join(bytes.fromhex(hashes[k]) for k in sorted(hashes)))
                    for view in _VIEWS:
                        raw, x, refs = db.execute(
                            "SELECT manifest_json, features_parquet, requests_parquet "
                            "FROM feature_artifacts WHERE artifact_id=?", (ids[view],)
                        ).fetchone()
                        meta = json.loads(raw)
                        for name, value in zip(_FILES, (canonical_json(meta), x, refs), strict=True):
                            archive.writestr(ZipInfo(f"{dataset}/{view}/{name}"), value)
        return file_sha256(target)


def stage(plan, bundle: Path, sha256: str, workspace: Path):
    """Install verified features only in an empty job's data/jev_cache directory."""
    pin = _panel(plan)
    workspace = workspace.absolute()
    parent = paths.staging_data_dir(workspace)
    if parent.resolve() != parent or not workspace.is_dir():
        raise ValueError("Use an existing, unlinked workspace")
    dest = parent / "jev_cache"
    parent.mkdir(parents=True, exist_ok=True)
    with file_lock(parent / ".stage-features.lock"):
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        if file_sha256(bundle) != sha256:
            raise ValueError("Feature transfer checksum mismatch")
        with staging_directory(parent) as tmp, ZipFile(bundle) as archive:
            expected = {"release.json", *(n for *_, files in _paths(plan) for n in files)}
            expected.update(f"{dataset}/payloads.sha256" for dataset in plan["datasets"])
            if (set(archive.namelist()) != expected or len(archive.infolist()) != len(expected)
                    or any(i.compress_type != ZIP_STORED for i in archive.infolist())
                    or json.loads(archive.read("release.json")) != [_SCHEMA, digest(plan)]):
                raise ValueError("Feature archive differs from the reviewed plan")
            ready = tmp / "ready"
            ready.mkdir()
            recipe = None
            keys = set()
            for dataset, view, key, names in _paths(plan):
                path = ready / f"{dataset}.sqlite3"
                with closing(sqlite3.connect(path)) as db, db:
                    if view == _VIEWS[0]:
                        db.execute(_TABLE)
                    raw, x, refs = (archive.read(n) for n in names)
                    db.execute("INSERT INTO feature_artifacts VALUES (?,?,?,?)", (key, raw.decode(), x, refs))
                    current = _check(db, key, dataset, view, pin, keys=keys)
                    if view == _VIEWS[0]:
                        recipe = current
                    elif current != recipe:
                        raise ValueError("The two feature views have conflicting identities")
                    else:
                        data = archive.read(f"{dataset}/payloads.sha256")
                        if len(data) != 32 * len(keys):
                            raise ValueError("Missing or unexpected request hashes")
                        db.execute("CREATE TABLE payload_hashes (request_key TEXT PRIMARY KEY,"
                                   " payload_sha256 BLOB NOT NULL)")
                        db.executemany("INSERT INTO payload_hashes VALUES (?,?)",
                                       ((k, data[32*i:32*i+32]) for i, k in enumerate(sorted(keys))))
                        keys.clear()
            if file_sha256(bundle) != sha256:
                raise ValueError("Feature archive changed during import")
            atomic_replace(ready, dest, fresh_directory=True)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("bundle", type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("pack").add_argument("source", type=Path)
    install = actions.add_parser("stage")
    install.add_argument("sha256")
    install.add_argument("workspace", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    if args.action == "pack":
        print(pack(plan, args.source, args.bundle))
    else:
        print(stage(plan, args.bundle, args.sha256, args.workspace))


if __name__ == "__main__":
    main()
