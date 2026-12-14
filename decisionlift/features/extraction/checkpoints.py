"""Explicit connected-host staging of pinned self-hosted weights onto PROJECT.

No download on import. Run only when ready for the selected GPU pilot:
python -m decisionlift.features.extraction.checkpoints --provider liquid
"""

import argparse
import json
import os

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


def checkpoint_path(provider):
    return paths.checkpoints_dir("decision_models", paths.output_component(provider))


def checkpoint_files(folder):
    from decisionlift.features.extraction.checkpoint_hashes import hashes

    return hashes(folder)


def verify_checkpoint(provider):
    folder = checkpoint_path(provider)
    manifest = json.loads((folder / "_JEVPFN_CHECKPOINT.json").read_text(encoding="utf-8"))
    actual = checkpoint_files(folder)
    candidate = checkpoint_settings(provider)
    model = registry.decision_model(provider)
    if (
        manifest["provider"] != provider
        or manifest.get("model") != candidate["model"]
        or manifest["revision"] != candidate["revision"]
        or actual != manifest["files"]
    ):
        mismatches = [{"file": k, "missing": k not in actual, "extra": k not in manifest["files"]}
                      for k in sorted(set(actual) | set(manifest["files"])) if actual.get(k) != manifest["files"].get(k)]
        raise ValueError("Checkpoint files differ from their staged immutable identity: " + json.dumps(mismatches))
    for name in getattr(model, "required_tokenizer_files", ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")):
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
    if getattr(model, "audit_runtime_assets", True):
        for name in asset_urls(provider):
            if file_sha256(folder / name) != file_sha256(paths.tokenizer_dir(provider) / name):
                raise ValueError("Runtime source differs from the audited provider assets")
    return folder, digest(manifest)


def stage(provider):
    from decisionlift.core.platform import require_cpu_staging, storage_policy_failures

    failures = storage_policy_failures(os.environ.get("SLURM_CLUSTER_NAME"))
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
        _download(provider, candidate, folder)


def _download(provider, candidate, folder):
    # HF constants are fixed at first import. Explicit cache_dir alone does not redirect
    # the potentially large Xet download cache away from HOME/personal storage.
    os.environ["HF_HOME"] = str(paths.checkpoints_dir("huggingface"))
    os.environ["HF_HUB_CACHE"] = str(paths.checkpoints_dir("huggingface", "hub"))
    os.environ["HF_XET_CACHE"] = str(paths.checkpoints_dir("huggingface", "xet"))
    from huggingface_hub import snapshot_download

    stage_tokenizers([provider])
    cache = paths.checkpoints_dir("huggingface", "hub")
    snapshot_download(
        candidate["model"], revision=candidate["revision"], local_dir=folder, cache_dir=cache
    )
    if getattr(registry.decision_model(provider), "audit_runtime_assets", True):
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
        for file in Path(source).rglob("*"):
            if file.is_file():
                link = base / file.relative_to(source)
                link.parent.mkdir(parents=True, exist_ok=True)
                if link.exists() or link.is_symlink():
                    if not link.is_file() or file_sha256(link) != file_sha256(file):
                        raise ValueError("Existing base checkpoint differs from the pinned source")
                else:
                    link.symlink_to(file.resolve())
        manifest["base"] = {
            "model": candidate["base_model"],
            "revision": candidate["base_model_revision"],
            "files": checkpoint_files(base),
        }
    destination = folder / "_JEVPFN_CHECKPOINT.json"
    if destination.exists() and json.loads(destination.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Checkpoint manifest changed; preserve the old checkpoint separately")
    write_json(destination, manifest)
    print(f"Staged and fingerprinted {provider}: {folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", required=True, choices=tuple(open_models()))
    parser.add_argument("--verify", action="store_true", help="check the installed files without downloading")
    args = parser.parse_args()
    if args.verify:
        folder, identity = verify_checkpoint(args.provider)
        print(json.dumps({"provider": args.provider, "folder": str(folder), "checkpoint_sha256": identity}))
        return
    stage(args.provider)


if __name__ == "__main__":
    main()
