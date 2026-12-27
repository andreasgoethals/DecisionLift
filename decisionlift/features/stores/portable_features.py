"""Read-only notebook inputs copied from completed VSC feature publications."""

import json
import os
import shutil
import sqlite3
import zipfile
from contextlib import closing
from pathlib import Path

import pandas as pd

from decisionlift.core.registry import load_catalog, selected_entries
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.files import ReplacementBlocked, staging_directory
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import digest, file_sha256
from decisionlift.features.stores.features import feature_inventory


def portable_path(dataset_id):
    return paths.jev_cache_path("decision_features") / f"{paths.output_component(dataset_id)}.sqlite3"


def _overlay(dataset_id):
    """The staged, read-only feature directory is independent of working and durable storage."""
    root = os.environ.get("DECISIONLIFT_FEATURE_STORE")
    if not root:
        return None
    directory = Path(root)
    if not directory.is_absolute() or directory.resolve() != directory or not directory.is_dir():
        raise ValueError("Expected an absolute staged feature directory")
    path = directory / f"{paths.output_component(dataset_id)}.sqlite3"
    if path.is_symlink():
        raise ValueError("Unexpected linked feature store")
    return path if path.is_file() else None


def feature_source(dataset_id, provider):
    """Select only the added provider from the overlay. Keep the existing cohort in place."""
    overlay = _overlay(dataset_id)
    if overlay and feature_inventory(overlay).provider.eq(provider).any():
        return overlay
    return paths.dataset_cache_path(dataset_id)


def artifact_source(dataset_id, artifact_id):
    """Locate an explicitly pinned artifact without changing unrelated providers."""
    overlay = _overlay(dataset_id)
    if overlay and feature_inventory(overlay).artifact_id.eq(artifact_id).any():
        return overlay
    return paths.dataset_cache_path(dataset_id)


def notebook_inventory(dataset_id):
    canonical = paths.dataset_cache_path(dataset_id)
    portable = portable_path(dataset_id)
    tables = [feature_inventory(canonical).assign(feature_store=str(canonical), portable=False)]
    if overlay := _overlay(dataset_id):
        # Candidate inference stores have the raw responses. Imported feature
        # archives carry only the verified semantic hashes.
        with closing(sqlite3.connect(overlay.as_uri() + "?mode=ro", uri=True)) as db:
            native = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='responses'").fetchone()
        tables.insert(0, feature_inventory(overlay).assign(feature_store=str(overlay), portable=native is None))
    if portable.is_file():
        tables.append(feature_inventory(portable).assign(feature_store=str(portable), portable=True))
    return pd.concat(tables, ignore_index=True).drop_duplicates("artifact_id", keep="first")


def source_payload_hashes(db, block):
    """Verify each provider-specific request and return the provider-neutral question digest."""
    identity = block.manifest["identity"]
    keys = block.requests.request_key.dropna().unique().tolist()
    result = {}
    for offset in range(0, len(keys), 400):
        batch = keys[offset : offset + 400]
        query = (
            "SELECT request_key,payload_json,settings_json FROM responses "
            "WHERE kind='verified_response' AND request_key IN ("
            + ",".join("?" for _ in batch)
            + ")"
        )
        for key, payload_json, settings_json in db.execute(query, batch):
            payload, settings = json.loads(payload_json), json.loads(settings_json)
            if digest({"payload": payload, "settings": settings}) != key:
                raise ValueError("Stored request checksum mismatch")
            for name in ("provider", "model", "version"):
                if settings.get(name, "jev" if name == "provider" else None) != identity[name]:
                    raise ValueError("Feature artifact and cached provider settings differ")
            result[key] = digest(payload)
    if set(result) != set(keys):
        raise ValueError("Feature artifact is missing its source responses")
    return result


def verified_payload_hashes(path, keys):
    """Load semantic digests verified against actual request bytes during export."""
    keys = list(keys)
    hashes = {}
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for offset in range(0, len(keys), 400):
            batch = keys[offset:offset + 400]
            placeholders = ",".join("?" for _ in batch)
            for key, value in db.execute(
                f"SELECT request_key,payload_sha256 FROM payload_hashes WHERE request_key IN ({placeholders})",
                batch,
            ):
                if not isinstance(value, bytes) or len(value) != 32:
                    raise ValueError("Malformed portable payload digest")
                hashes[key] = value.hex()
    if hashes.keys() != set(keys):
        raise ValueError("Portable feature artifact is missing verified request digests")
    return hashes


def _include_previous_blocks(candidate, previous):
    """Merge into a staged store so a failed import leaves the installed copy intact."""
    with closing(sqlite3.connect(candidate.resolve().as_uri(), uri=True)) as db, db:
        db.execute("ATTACH DATABASE ? AS previous", (previous.resolve().as_uri() + "?mode=ro",))
        for table, key, values in (
            ("feature_artifacts", "artifact_id", ("manifest_json", "features_parquet", "requests_parquet")),
            ("payload_hashes", "request_key", ("payload_sha256",)),
        ):
            mismatch = " OR ".join(f"old.{column} IS NOT new.{column}" for column in values)
            if db.execute(
                f"SELECT 1 FROM previous.{table} old JOIN main.{table} new USING ({key}) "
                f"WHERE {mismatch} LIMIT 1"
            ).fetchone():
                raise ValueError(f"Conflicting portable records in {table}")
            db.execute(
                f"INSERT INTO main.{table} SELECT old.* FROM previous.{table} old "
                f"WHERE NOT EXISTS (SELECT 1 FROM main.{table} new WHERE new.{key}=old.{key})"
            )


def import_bundle(bundle, expected_sha256, *, add_providers=False):
    """Verify a complete snapshot before publishing its per-dataset notebook stores."""
    if paths.on_cluster():
        raise RuntimeError("Portable decision feature import is for the local notebooks")
    bundle = Path(bundle)
    if file_sha256(bundle) != expected_sha256:
        raise ValueError("Feature bundle checksum differs from the cluster export receipt")
    expected = {
        e["id"] for e in selected_entries(load_catalog(), load_yaml("feature_creation"))
    }
    root = paths.jev_cache_path("decision_features")
    root.mkdir(parents=True, exist_ok=True)
    with (
        file_lock(root / ".import.lock"),
        staging_directory(root) as staging,
        zipfile.ZipFile(bundle) as archive,
    ):
        report = json.loads(archive.read("manifest.json"))
        datasets = report["datasets"]
        providers = set(report["providers"])
        members = archive.namelist()
        if (
            report["schema"] != "jevpfn.decision-features.v1"
            or not providers
            or set(report["jobs"]) != providers
            or len(providers) != len(report["providers"])
            or any(len(ids) != len(expected) or len(set(ids)) != len(ids) for ids in report["jobs"].values())
            or len(datasets) != len(expected)
            or {r["dataset_id"] for r in datasets} != expected
            or len(members) != len(datasets) + 1
            or set(members) != {"manifest.json", *(f"{d}.sqlite3" for d in expected)}
        ):
            raise ValueError("Incomplete decision feature bundle")
        checked = []
        for row in datasets:
            destination = portable_path(row["dataset_id"])
            if row["path"] != destination.name or archive.getinfo(row["path"]).file_size != row["bytes"]:
                raise ValueError("Feature bundle file identity differs")
            candidate = Path(staging) / destination.name
            with archive.open(row["path"]) as source, candidate.open("wb") as target:
                shutil.copyfileobj(source, target)
            if file_sha256(candidate) != row["sha256"]:
                raise ValueError("Portable dataset store checksum differs")
            inventory = feature_inventory(candidate)
            if (
                set(inventory.artifact_id) != set(row["artifacts"])
                or set(inventory.dataset_id) != {row["dataset_id"]}
                or len(inventory) != 2 * len(providers)
                or set(zip(inventory.provider, inventory.representation, strict=True))
                != {(p, rep) for p in providers for rep in ("joint", "per_column")}
            ):
                raise ValueError("Portable dataset does not contain the entire provider roster")
            if destination.exists():
                previous = feature_inventory(destination)
                if add_providers:
                    identities = pd.concat([previous, inventory], ignore_index=True).drop_duplicates("artifact_id")
                    if identities.duplicated(["provider", "representation"]).any():
                        raise ValueError("Incoming snapshot would mix versions of an installed provider")
                elif not set(previous.artifact_id) <= set(inventory.artifact_id):
                    raise ValueError("Incoming snapshot would drop previously downloaded artifacts")
                # Even a full refresh must agree with installed values and preserve
                # previously verified request digests. Identical IDs only bind the recipe.
                _include_previous_blocks(candidate, destination)
                if set(feature_inventory(candidate).artifact_id) != set(previous.artifact_id) | set(inventory.artifact_id):
                    raise ValueError("Portable feature union is incomplete")
            checked.append((candidate, destination))
        _install_stores(checked, Path(staging))
    return report


def _install_stores(checked, staging):
    """Roll back earlier dataset swaps if installing a later one fails."""
    backups = staging / "previous"
    backups.mkdir()
    installed = []
    try:
        for candidate, destination in checked:
            previous = None
            if destination.exists():
                previous = backups / destination.name
                try:
                    os.link(destination, previous)
                except OSError:
                    shutil.copyfile(destination, previous)
            candidate.replace(destination)
            installed.append((destination, previous))
    except BaseException as original:
        recoveries = []
        for destination, previous in reversed(installed):
            try:
                if previous is None:
                    destination.unlink()
                else:
                    previous.replace(destination)
            except OSError as exc:
                if previous is not None:
                    recoveries.append(f"Restore {destination} from {previous}. {exc}")
                else:
                    original.add_note(f"Could not roll back new file {destination}. {exc}")
        if recoveries:
            # Leave every remaining backup available even if a file lock
            # prevents moving it to a second recovery location.
            raise ReplacementBlocked(" ".join(recoveries)) from original
        raise
