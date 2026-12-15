"""Verify an open-weight component offline, independently of any staging directory."""

import json
import re
from pathlib import Path

from decisionlift.core.utils.serialization import digest, file_sha256
from decisionlift.features.catalog import checkpoint_settings


def checkpoint_pins(candidate: dict) -> dict:
    names = ("model", "revision", "base_model", "base_model_revision", "runtime_revision", "tokenizer_revision")
    return {key: candidate[key] for key in names if key in candidate}


def _reference_index():
    path = Path(__file__).resolve().parents[1] / "suites/weights.json"
    data = json.loads(path.read_bytes())
    if data["schema"] != "decisionlift.weight-index/1":
        raise ValueError("Unknown reference weight inventory")
    return data


def reference_manifest(provider: str, candidate: dict) -> dict | None:
    """Check release bytes if this is a reviewed participant. Other plug-ins own their pins."""
    reference = _reference_index()["providers"].get(provider)
    if reference is None:
        return None
    if reference["pins"] != checkpoint_pins(candidate):
        raise ValueError(f"{provider}: the release name is reserved for its reviewed weight and runtime pins. "
                         "Use a separate plug-in name for a new revision.")
    if digest(reference["manifest"]) != reference["checkpoint_sha256"]:
        raise ValueError("Reference weight manifest is inconsistent")
    return reference["manifest"]


def weight_inventory(provider: str, *, inventory: Path | None = None) -> dict:
    """Read the packaged release index or an independently supplied trusted inventory.

    The registry pins identify the implementation. A custom inventory additionally
    supplies expected file hashes, so its provenance must be trusted by the caller.
    """
    pins = checkpoint_pins(checkpoint_settings(provider))
    doc = json.loads(Path(inventory).read_bytes()) if inventory else _reference_index()
    if doc.get("schema") == "decisionlift.weight-index/1":
        if provider not in doc["providers"]:
            raise ValueError(f"No recorded hashes for {provider}. Supply a trusted inventory.")
        doc = doc["providers"][provider]
    manifest = doc.get("manifest", {})
    if (doc.get("schema") != "decisionlift.weight-inventory/1"
            or doc.get("provider") != provider or doc.get("pins") != pins
            or manifest.get("provider") != provider or manifest.get("model") != pins["model"]
            or manifest.get("revision") != pins["revision"]
            or doc.get("checkpoint_sha256") != digest(manifest)):
        raise ValueError(f"Weight inventory differs from the registered identity of {provider}")
    base = manifest.get("base")
    if ("base" in manifest) != ("base_model" in pins) or ("base" in manifest and (
        not isinstance(base, dict) or base.get("model", pins["base_model"]) != pins["base_model"]
        or base.get("revision") != pins["base_model_revision"]
    )):
        raise ValueError("Weight inventory has the wrong base checkpoint")
    for snapshot in ([manifest, base] if base is not None else [manifest]):
        files = snapshot.get("files")
        if not isinstance(files, dict) or not files or any(
            not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)
            for value in files.values()
        ):
            raise ValueError("Weight inventory requires file checksums")
    return doc


def verify_weights(provider: str, directory: Path, *, base: Path | None = None,
                   inventory: Path | None = None) -> dict:
    """Read and hash all snapshot files, including optional base weights. No network or writes."""
    doc = weight_inventory(provider, inventory=inventory)
    manifest = doc["manifest"]
    if ("base" in manifest) != (base is not None):
        raise ValueError("Supply a separate base directory exactly when the model uses one")
    for folder, part in [(directory, manifest), (base, manifest.get("base"))]:
        if part is None:
            continue
        root = Path(folder)
        expected = part["files"]
        # Enumerate local names rather than ever opening a path from a supplied manifest.
        # HF snapshot files may be links to a separate content-addressed blob cache.
        found = {f.relative_to(root).as_posix(): f for f in root.rglob("*")
                 if f.is_file() and ".cache" not in f.relative_to(root).parts
                 and f.name != "_JEVPFN_CHECKPOINT.json"}
        if found.keys() != expected.keys():
            raise ValueError(f"{provider} snapshot file list differs: {sorted(found.keys() ^ expected.keys())[:5]}")
        for name, file in found.items():
            if file_sha256(file) != expected[name]:
                raise ValueError(f"{provider} checksum differs for {name}")
    return doc
