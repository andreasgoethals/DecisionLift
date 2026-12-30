"""Explicit connected-host staging of pinned self-hosted weights onto PROJECT.

No download on import. Run only when ready for the selected GPU pilot:
python -m decisionlift.features.extraction.checkpoints --provider liquid
"""

import argparse
import json
from datetime import UTC, datetime

from decisionlift.core import platform as _platform
from decisionlift.core import registry
from decisionlift.core.utils import paths
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import digest, file_sha256, write_json
from decisionlift.features.catalog import (
    asset_urls,
    checkpoint_settings,
    open_models,
    stage_tokenizers,
)
from decisionlift.features.weights import checkpoint_pins as _pins
from decisionlift.features.weights import reference_manifest


def checkpoint_path(provider):
    return paths.checkpoints_dir("decision_models", paths.output_component(provider))


def checkpoint_files(folder):
    from decisionlift.features.extraction.checkpoint_hashes import hashes

    return hashes(folder)


def verify_checkpoint(provider):
    folder = checkpoint_path(provider)
    manifest = json.loads((folder / "_JEVPFN_CHECKPOINT.json").read_text(encoding="utf-8"))
    return _validate_checkpoint(provider, folder, manifest, checkpoint_files(folder))


def _validate_checkpoint(provider, folder, manifest, actual):
    candidate = checkpoint_settings(provider)
    model = registry.decision_model(provider)
    if (
        manifest["provider"] != provider
        or manifest.get("model") != candidate["model"]
        or manifest["revision"] != candidate["revision"]
        or not actual
        or actual != manifest["files"]
    ):
        mismatches = [{"file": k, "missing": k not in actual, "extra": k not in manifest["files"]}
                      for k in sorted(set(actual) | set(manifest["files"])) if actual.get(k) != manifest["files"].get(k)]
        raise ValueError("Checkpoint files differ from their staged immutable identity: " + json.dumps(mismatches))
    for name in model.required_tokenizer_files:
        if file_sha256(folder / name) != file_sha256(paths.tokenizer_dir(provider) / name):
            raise ValueError("Inference checkpoint and audited tokenizer differ")
    if "base" in manifest and not candidate.get("base_model"):
        raise ValueError("Unexpected base checkpoint for a standalone model")
    if candidate.get("base_model"):
        base = paths.checkpoints_dir("decision_models", provider + "_base")
        expected = manifest.get("base")
        # Legacy adapter manifests record just the base commit and every file
        # hash. Keep their signed bytes unchanged. New ones also bind the name.
        if (
            not isinstance(expected, dict)
            or (set(expected) != {"revision", "files"} and expected.get("model") != candidate["base_model"])
            or expected.get("revision") != candidate["base_model_revision"]
            or not expected.get("files")
            or checkpoint_files(base) != expected["files"]
        ):
            raise ValueError("Separate base checkpoint differs from the staged identity")
    if model.audit_runtime_assets:
        for name in asset_urls(provider):
            if file_sha256(folder / name) != file_sha256(paths.tokenizer_dir(provider) / name):
                raise ValueError("Runtime source differs from the audited provider assets")
    # A self-consistent local marker is insufficient for release participants. Compare
    # the file maps as legacy adapter seals omit the redundant name of the base.
    reference = reference_manifest(provider, candidate)
    if reference is not None and (
        actual != reference["files"]
        or manifest.get("base", {}).get("files") != reference.get("base", {}).get("files")
    ):
        raise ValueError(f"{provider}: files differ from the independently verified release weights")
    return folder, digest(manifest)


def _receipts(provider, identity):
    return paths.checkpoints_dir("decision_model_receipts", paths.output_component(provider), identity)


def inventory(provider):
    """Portable inventory. Leave retrieval times unknown for undated legacy checkpoints."""
    folder, identity = verify_checkpoint(provider)
    manifest = json.loads((folder / "_JEVPFN_CHECKPOINT.json").read_bytes())
    if digest(manifest) != identity:
        raise ValueError("Checkpoint changed during verification")
    pins = _pins(checkpoint_settings(provider))
    receipts = []
    for path in sorted(_receipts(provider, identity).glob("*.json")):
        receipt = json.loads(path.read_bytes())
        if (path.stem != digest(receipt) or receipt.get("schema") != "decisionlift.retrieval/1"
                or receipt.get("provider") != provider or receipt.get("checkpoint_sha256") != identity
                or receipt.get("pins") != pins):
            raise ValueError(f"Invalid retrieval receipt for {provider}")
        start, end = (datetime.fromisoformat(receipt[key]) for key in ("started_at", "retrieved_at"))
        if start.tzinfo != UTC or end.tzinfo != UTC or end < start:
            raise ValueError(f"Invalid UTC retrieval time for {provider}")
        receipts.append(receipt)
    return {
        "schema": "decisionlift.weight-inventory/1", "provider": provider,
        "checkpoint_sha256": identity, "pins": pins, "manifest": manifest,
        "verified_at": datetime.now(UTC).isoformat(),
        "retrieved_at": min((r["retrieved_at"] for r in receipts), default=None),
        "retrievals": sorted(receipts, key=lambda r: r["retrieved_at"]),
    }


def stage(provider):
    from decisionlift.core.platform import require_cpu_staging, storage_policy_failures

    failures = storage_policy_failures(_platform.job_context()["cluster"])
    if failures:
        raise ValueError("; ".join(failures))
    require_cpu_staging()
    candidate = checkpoint_settings(provider)
    folder = paths.require_project_output(checkpoint_path(provider))
    # Lock outside the immutable tree. Concurrent launches must never hash a half-filled
    # checkpoint, or overwrite a tokenizer before checking an existing manifest.
    with file_lock(folder.parent / ".locks" / (folder.name + ".lock"), timeout=7200):
        if (folder / "_JEVPFN_CHECKPOINT.json").exists():
            verify_checkpoint(provider)
            print(f"Checkpoint already staged and verified: {folder}", flush=True)
            return
        # A partial snapshot can only be resumed for the same immutable pins.
        intent = folder.parent / ".locks" / (folder.name + ".pins.json")
        if intent.exists():
            if json.loads(intent.read_bytes()) != _pins(candidate):
                raise ValueError("A different revision was staged here. Use a new provider ID")
        elif folder.exists() and any(folder.iterdir()):
            raise ValueError("Unidentified partial checkpoint. Preserve it for review before staging")
        else:
            write_json(intent, _pins(candidate))
        _download(provider, candidate, folder)


def _download(provider, candidate, folder):
    # HF constants are fixed at first import. Explicit cache_dir alone does not redirect
    # the potentially large Xet download cache away from HOME/personal storage.
    paths.configure_hub_cache()
    import huggingface_hub
    from huggingface_hub import snapshot_download

    started = datetime.now(UTC).isoformat()
    stage_tokenizers([provider])
    model = registry.decision_model(provider)
    required = list(model.required_tokenizer_files)
    if model.audit_runtime_assets:
        required.extend(asset_urls(provider))
    missing = [name for name in dict.fromkeys(required) if not (paths.tokenizer_dir(provider) / name).is_file()]
    if missing:
        raise ValueError(f"{provider}: missing audited files before checkpoint download: {missing}. "
                         "Check stage_tokenizer() and required_tokenizer_files.")
    cache = paths.checkpoints_dir("huggingface", "hub")
    snapshot_download(
        candidate["model"], revision=candidate["revision"], local_dir=folder, cache_dir=cache
    )
    if model.audit_runtime_assets:
        import shutil
        for name in asset_urls(provider):
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            source = paths.tokenizer_dir(provider) / name
            if target.exists() and file_sha256(target) != file_sha256(source):
                raise ValueError("Runtime source/checkpoint conflict; no files were overwritten")
            if not target.exists():
                shutil.copyfile(source, target)
    manifest = {
        "provider": provider,
        "model": candidate["model"],
        "revision": candidate["revision"],
        "files": checkpoint_files(folder),
    }
    if candidate.get("base_model"):
        # Populate the HF cache used by the publisher's base-model ID lookup, and retain
        # a portable directory for verification. Symlinks avoid a second physical copy.
        source = snapshot_download(
            candidate["base_model"], revision=candidate["base_model_revision"], cache_dir=cache
        )
        from pathlib import Path

        base = paths.checkpoints_dir("decision_models", provider + "_base")
        base.mkdir(parents=True, exist_ok=True)
        if any(base.rglob(".copy-*")):
            raise ValueError("Unfinished base checkpoint copy. Inspect the staging directory before sealing.")
        for file in Path(source).rglob("*"):
            if file.is_file():
                link = base / file.relative_to(source)
                link.parent.mkdir(parents=True, exist_ok=True)
                if link.exists() or link.is_symlink():
                    if not link.is_file() or file_sha256(link) != file_sha256(file):
                        raise ValueError("Existing base checkpoint differs from the pinned source")
                else:
                    try:
                        link.symlink_to(file.resolve())
                    except OSError:
                        # Windows accounts may lack symlink privileges. Prefer a hard
                        # link, then a verified copy if the cache is on another volume.
                        try:
                            link.hardlink_to(file.resolve())
                        except OSError:
                            import shutil
                            import tempfile

                            from decisionlift.core.utils.files import staging_parent

                            with tempfile.TemporaryDirectory(dir=staging_parent(link.parent), prefix=".copy-") as tmp:
                                pending = Path(tmp) / link.name
                                shutil.copyfile(file, pending)
                                if file_sha256(pending) != file_sha256(file):
                                    raise ValueError("Base checkpoint copy differs from its source") from None
                                pending.replace(link)
        manifest["base"] = {
            "model": candidate["base_model"],
            "revision": candidate["base_model_revision"],
            "files": checkpoint_files(base),
        }
    # Validate assets and the separate base before exposing a completion marker.
    _, identity = _validate_checkpoint(provider, folder, manifest, manifest["files"])
    receipt = {
        "schema": "decisionlift.retrieval/1", "provider": provider,
        "pins": _pins(candidate), "checkpoint_sha256": identity,
        "source": "huggingface_hub.snapshot_download", "cache_reuse_possible": True,
        "client_version": getattr(huggingface_hub, "__version__", None),
        "started_at": started, "retrieved_at": datetime.now(UTC).isoformat(),
    }
    destination = folder / "_JEVPFN_CHECKPOINT.json"
    if destination.exists() and json.loads(destination.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Checkpoint manifest changed; preserve the old checkpoint separately")
    write_json(_receipts(provider, identity) / (digest(receipt) + ".json"), receipt)
    write_json(destination, manifest)
    print(f"Staged and fingerprinted {provider}: {folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", required=True, choices=tuple(open_models()))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="check the installed files without downloading")
    mode.add_argument("--inventory", action="store_true", help="print verified hashes, pins and UTC retrieval history")
    args = parser.parse_args()
    if args.inventory:
        print(json.dumps(inventory(args.provider), sort_keys=True))
        return
    if args.verify:
        folder, identity = verify_checkpoint(args.provider)
        print(json.dumps({"provider": args.provider, "folder": str(folder), "checkpoint_sha256": identity}))
        return
    stage(args.provider)


if __name__ == "__main__":
    main()
