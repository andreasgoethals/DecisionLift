"""Export PROJECT/DATA results together, then import locally without overwriting caches.

No SSH, deletion, credentials, weights, environments or raw datasets are involved.
Use scp to download the resulting ZIP. An interrupted import can be repeated safely.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import zipfile
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from uuid import uuid4

from decisionlift.core.utils import paths, structure
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.files import staging_directory
from decisionlift.core.utils.locking import file_lock, transaction_lock
from decisionlift.core.utils.serialization import file_sha256, write_json
from decisionlift.features.stores.merge import merge_cache, snapshot, validate_cache
from decisionlift.platform.vsc.maintenance import cv_lock_path


def transfer_dir():
    return paths.require_project_output(paths.large_outputs_dir() / "transfers")


def _safe_relative(value):
    path = PurePosixPath(value)
    if (
        not value
        or not path.parts
        or path.is_absolute()
        or any(p in {".", ".."} or ":" in p or "\\" in p for p in path.parts)
    ):
        raise ValueError("Unsafe transfer path")
    if path.as_posix() != value:
        raise ValueError("Noncanonical transfer path")
    return path


def _output_files(output_root, *, include_token_counts):
    """Stay out of detached source trees, transfers, and rebuildable audit shards."""
    for group in sorted(paths.layout().top_level):
        root = output_root / group
        if root.is_symlink() or not root.exists():
            continue
        for directory, folders, names in root.walk(on_error=_raise_walk_error):
            relative = directory.relative_to(output_root)
            folders[:] = sorted(
                name for name in folders
                if ".incomplete_" not in name
                and not cv_lock_path(relative / name)
                and not (name == "shards" and "token_audit" in relative.parts)
                and not (name == "token_audit" and not include_token_counts)
                and not (name == "figures" and len(relative.parts) <= 2)
            )
            for name in sorted(names):
                source = directory / name
                if (name.startswith(".") or ".incomplete_" in name or source.suffix in {".lock", ".partial"}
                        or name.endswith(("-wal", "-shm", "-journal")) or source.is_symlink()
                        or not source.is_file()):
                    continue
                yield source


def _raise_walk_error(error):
    # A missing or unreadable results directory cannot silently count as exported.
    raise error


def _write_member(archive, source, name):
    """Hash the exact bytes being archived, without another full read from GPFS."""
    sha = hashlib.sha256()
    before = source.stat()
    info = zipfile.ZipInfo.from_file(source, name, strict_timestamps=False)
    with source.open("rb") as src, archive.open(info, "w") as dst:
        while block := src.read(1024 * 1024):
            sha.update(block)
            dst.write(block)
    after = source.stat()
    if (not os.path.samestat(before, after) or before.st_size != info.file_size
            or before.st_mtime_ns != after.st_mtime_ns or before.st_size != after.st_size):
        raise ValueError(f"Output changed during export: {source.name}")
    return sha.hexdigest(), info.file_size


def export_bundle(*, include_token_counts=True) -> Path:
    """Run after writers finish. Bundle is large, so it always lives on PROJECT on VSC."""
    if paths.on_cluster():
        from decisionlift.platform.vsc.preflight import storage_policy_failures

        failures = storage_policy_failures(os.environ.get("SLURM_CLUSTER_NAME"))
        if failures:
            raise ValueError("; ".join(failures))
    root = transfer_dir()
    root.mkdir(parents=True, exist_ok=True)
    bundle_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    destination = root / f"JEVPFN_{bundle_id}.zip"
    records, seen = [], {}
    with staging_directory(root) as scratch:
        # A failed export removes only its private archive and snapshots.
        partial = Path(scratch) / destination.with_suffix(".partial").name
        with zipfile.ZipFile(
            partial, "x", compression=zipfile.ZIP_STORED, allowZip64=True
        ) as archive:

            def add(source, logical_path, kind):
                _safe_relative(logical_path)
                name = f"files/{len(records):06d}/{source.name}"
                existing = None
                if logical_path in seen:
                    existing = file_sha256(source)
                    if seen[logical_path] == existing:
                        return
                    if _prediction_root(PurePosixPath(logical_path)) is not None:
                        raise ValueError(f"Different prediction files across transfer tiers: {logical_path}")
                    # Same relative path on the two tiers must not erase either copy.
                    p = PurePosixPath(logical_path)
                    logical_path = str(p.with_name(f"{p.stem}__{existing[:12]}{p.suffix}"))
                    if logical_path in seen:
                        if seen[logical_path] == existing:
                            return
                        raise ValueError("Conflicting versioned transfer path")
                sha, size = _write_member(archive, source, name)
                if existing and sha != existing:
                    raise ValueError("Output changed between transfer tiers")
                seen[logical_path] = sha
                records.append(
                    {
                        "member": name,
                        "path": logical_path,
                        "kind": kind,
                        "sha256": sha,
                        "bytes": size,
                    }
                )

            for source in sorted(paths.jev_cache_path().glob("*.sqlite3")):
                with file_lock(source.with_suffix(".extraction.lock"), timeout=1):
                    copied = snapshot(source, Path(scratch) / source.name)
                dataset_id = validate_cache(copied)
                if source.stem != dataset_id:
                    raise ValueError("Dataset cache filename and identity differ")
                add(copied, f"data/jev_cache/{source.name}", "cache")
                copied.unlink()
            from decisionlift.features.extraction.text_embeddings import (
                validate as validate_embeddings,
            )

            for source in sorted(paths.jev_cache_path("text_embeddings").rglob("*.sqlite3")):
                with file_lock(source.with_suffix(".lock"), timeout=1):
                    relative = source.relative_to(paths.jev_cache_path("text_embeddings"))
                    copied = snapshot(source, Path(scratch) / "embeddings" / relative)
                if validate_embeddings(copied)["dataset_id"] != source.stem:
                    raise ValueError("Embedding cache filename and identity differ")
                add(copied, f"data/text_embeddings/{relative.as_posix()}", "embedding_cache")
                copied.unlink()
            for tier, output_root in enumerate(
                dict.fromkeys([paths.large_outputs_dir(), paths.outputs_dir()])
            ):
                for source in _output_files(output_root, include_token_counts=include_token_counts):
                    relative = source.relative_to(output_root)
                    logical = f"{paths.OUTPUT_DIR_NAME}/{relative.as_posix()}"
                    if source.suffix == ".sqlite3":
                        # Share the worker's GPFS fence for the entire snapshot.
                        with transaction_lock(source):
                            copied = snapshot(source, Path(scratch) / str(tier) / relative)
                        add(copied, logical, "output")
                        copied.unlink()
                    else:
                        add(source, logical, "output")
            manifest = {
                "schema": "jevpfn.transfer.v1",
                "bundle_id": bundle_id,
                "created_utc": datetime.now(UTC).isoformat(),
                "files": records,
                "omitted": [
                    "weights",
                    "environments",
                    "raw datasets",
                    "prepared inputs",
                    "token audit restart partitions",
                    "incomplete TAR bundles",
                    *([] if include_token_counts else ["rebuildable merged token counts"]),
                    "credentials",
                ],
            }
            archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        partial.rename(destination)
    write_json(
        paths.manifests_dir("0") / "transfers" / f"export_{bundle_id}.json",
        {
            "bundle_id": bundle_id,
            "bundle": str(destination),
            "sha256": file_sha256(destination),
            "files": len(records),
            "bytes": destination.stat().st_size,
        },
    )
    return destination


def _prediction_root(path):
    return next((p for p in path.parents if p.name == "predictions" and p.parent.name == "results"), None)


def _check_prediction_import(source, destination):
    """Refuse ambiguous prediction copies instead of publishing unreachable versioned files."""
    from decisionlift.results import packed_predictions as packs
    from decisionlift.results import prediction_index as index

    root = _prediction_root(destination)
    if root is None:
        return
    if destination.exists():
        raise ValueError(f"Conflicting prediction at {destination}. Import to a separate root for reconciliation.")
    if destination.name.startswith("@") and destination.name.endswith(".folds.sqlite3"):
        dataset = index._dataset(destination)
        index.check_references(source, root.parent / "evaluation" / f"{dataset}.sqlite3")
        phase = destination.parent
        with index._read(source) as incoming:
            for component, in incoming.execute("SELECT DISTINCT component FROM exports"):
                cell = phase / index._part(component) / dataset
                if not cell.exists():
                    continue
                members = {p.relative_to(cell).as_posix() for p in cell.rglob("fold_*.parquet")}
                if (cell / packs.NAME).exists():
                    members.update(p.relative_to(cell).as_posix() for p in packs.members(cell / packs.NAME))
                if any(incoming.execute(
                    "SELECT 1 FROM exports WHERE component=? AND member=?", (component, name)
                ).fetchone() for name in members):
                    raise ValueError(f"Conflicting local prediction for {component}/{dataset}")
    elif destination.name == packs.NAME:
        cell = destination.parent
        archive = index.location(cell)
        existing = index._read(archive) if archive.exists() else nullcontext()
        with index._read(source) as incoming, existing as sealed:
            for member, in incoming.execute("SELECT member FROM folds"):
                path = cell / packs._member(member)
                if path.exists() or (sealed is not None and sealed.execute(
                    "SELECT 1 FROM exports WHERE component=? AND member=?",
                    (cell.parent.name, member),
                ).fetchone()):
                    raise ValueError(f"Conflicting local prediction for {path}")
    elif destination.suffix == ".parquet" and packs.get(destination) is not None:
        raise ValueError(f"Conflicting local prediction for {destination}")


def _publish_file(source, destination, *, staged_sha256=None):
    """Keep both revisions on collision. Only a disposable, verified stage may be moved."""
    sha = staged_sha256 if staged_sha256 is not None else file_sha256(source)
    if destination.exists():
        prediction_db = destination.suffix == ".sqlite3" and _prediction_root(destination) is not None
        if prediction_db:
            from decisionlift.platform.vsc.scratch_stage import _backup_page_identity

            for db in (source, destination):
                if db.is_symlink() or any(Path(str(db) + s).exists() for s in ("-wal", "-journal", "-shm")):
                    raise ValueError(f"Linked or active prediction database: {db}")
            # SQLite backup changes header counters even for an unchanged fold.
            # Accept no differences to table contents or index pages.
            if _backup_page_identity(source) == _backup_page_identity(destination):
                return "reused", destination
        elif file_sha256(destination) == sha:
            return "reused", destination
    _check_prediction_import(source, destination)
    if destination.exists():
        destination = destination.with_name(
            f"{destination.stem}__vsc_{sha[:12]}{destination.suffix}"
        )
        if destination.exists():
            if file_sha256(destination) != sha:
                raise ValueError("Conflicting versioned output file")
            return "reused", destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    if staged_sha256 is not None and source.stat().st_dev == destination.parent.stat().st_dev:
        return _install_staged(source, destination, sha)
    with staging_directory(destination.parent) as scratch:
        temporary = Path(scratch) / "output.partial"
        shutil.copyfile(source, temporary)
        if file_sha256(temporary) != sha:
            raise ValueError("Source changed during output import")
        return _install_staged(temporary, destination, sha)


def _install_staged(temporary, destination, sha):
    """Expose one verified, disposable file. Never replace a concurrent import."""
    try:
        if os.name == "nt":
            temporary.rename(destination)
        else:
            os.link(temporary, destination)
    except FileExistsError:
        if not destination.is_symlink() and destination.is_file() and file_sha256(destination) == sha:
            return "reused", destination
        raise ValueError("Concurrent output import. Retry to retain both versions.") from None
    return "added", destination


def _combine_token_reports(source, destination):
    """Extend the notebook's summary without losing provider audits already held locally."""
    incoming = json.loads(source.read_text(encoding="utf-8"))
    existing = (
        json.loads(destination.read_text(encoding="utf-8")) if destination.exists() else incoming
    )
    records = {r["provider"]: r for r in existing["self_hosted"]}
    for report in incoming["self_hosted"]:
        prior = records.get(report["provider"])
        if prior is None or prior["audit_id"] == report["audit_id"]:
            records[report["provider"]] = report
        # Different audit identities are retained in the versioned incoming report;
        # they need review/recount, never automatic replacement of a local audit.
    for report in records.values():
        report["counts_database"] = str(
            paths.token_audit_dir() / f"{report['provider']}_{report['audit_id']}.sqlite3"
        )
    from decisionlift.features.catalog import HOSTED_UNAVAILABLE

    combined = {
        **existing,
        "self_hosted": list(records.values()),
        "hosted_unverified": {
            k: v
            for k, v in HOSTED_UNAVAILABLE.items()
            if k in load_yaml("extractors")["candidates"]
        },
        "imported_utc": datetime.now(UTC).isoformat(),
    }
    write_json(destination, combined)


@contextmanager
def _checked_member(archive, record, scratch):
    """Reuse a single staging slot and check the extracted bytes on every pass."""
    target = scratch / "member"
    if any((scratch / suffix).exists() for suffix in ("member-wal", "member-shm", "member-journal")):
        raise ValueError("A staged ledger is still open")
    with archive.open(record["member"]) as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst, length=1 << 20)
    if file_sha256(target) != record["sha256"]:
        raise ValueError("Transfer checksum mismatch")
    try:
        yield target
    finally:
        target.unlink(missing_ok=True)


def _check_cache(record, target, relative):
    if record["kind"] == "cache" and validate_cache(target) != relative.stem:
        raise ValueError("Cache dataset and filename differ")
    if record["kind"] == "embedding_cache":
        from decisionlift.features.extraction.text_embeddings import (
            encoder_id_for_model,
        )
        from decisionlift.features.extraction.text_embeddings import (
            validate as validate_embeddings,
        )

        recipe = validate_embeddings(target)
        encoder_id = encoder_id_for_model(recipe["encoder"]["model"], recipe["encoder"]["revision"])
        expected_parts = (
            ("data", "text_embeddings")
            + (() if encoder_id == "e5_small_v2" else (encoder_id,))
            + (relative.name,)
        )
        if relative.parts != expected_parts:
            raise ValueError("Embedding namespace differs from its model")
        if recipe["dataset_id"] != relative.stem:
            raise ValueError("Embedding dataset and filename differ")


def _preflight(archive, scratch):
    """Validate all paths, checksums and cache identities before the first merge."""
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise ValueError("Duplicate ZIP members")
    manifest = json.loads(archive.read("manifest.json"))
    if manifest.get("schema") != "jevpfn.transfer.v1":
        raise ValueError("Unknown transfer schema")
    bundle_id = paths.output_component(manifest["bundle_id"])
    expected = {"manifest.json"}
    logical_paths = set()
    prepared = []
    for record in manifest["files"]:
        member, relative = _safe_relative(record["member"]), _safe_relative(record["path"])
        if str(member) in expected or os.path.normcase(str(relative)) in logical_paths:
            raise ValueError("Duplicate manifest entry")
        expected.add(str(member))
        logical_paths.add(os.path.normcase(str(relative)))
        if record["kind"] in {"cache", "embedding_cache"}:
            folder = "jev_cache" if record["kind"] == "cache" else "text_embeddings"
            if (
                relative.parts[:2] != ("data", folder)
                or len(relative.parts)
                not in ((3, 4) if record["kind"] == "embedding_cache" else (3,))
                or relative.suffix != ".sqlite3"
            ):
                raise ValueError("Invalid cache destination")
        elif record["kind"] == "output":
            if (
                # Bundles exported before layout v5 carry the legacy root name.
                relative.parts[0] not in {paths.OUTPUT_DIR_NAME, structure.LEGACY_OUTPUT_ROOT}
                or cv_lock_path(relative)
                or len(relative.parts) < 3
                or relative.parts[1] in {"transfers", "figures"}
                # Notebook figures are local only (also the briefly used `<folder>/figures/`).
                or relative.parts[2:3] == ("figures",)
                or (relative.parts[1] in structure.GROUPS and relative.parts[3:4] == ("figures",))
            ):
                raise ValueError("Invalid output destination")
        else:
            raise ValueError("Unknown transfer file kind")
        info = archive.getinfo(str(member))
        if (
            info.is_dir() or info.file_size != record["bytes"]
            or (info.external_attr >> 16) & 0o170000 == 0o120000
        ):
            raise ValueError("Invalid archive size or symlink")
        if record["kind"] == "output":
            with archive.open(info) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
                    raise ValueError("Transfer checksum mismatch")
        else:
            with _checked_member(archive, record, scratch) as target:
                _check_cache(record, target, relative)
        prepared.append((record, relative))
    if set(names) != expected:
        raise ValueError("Unexpected archive members")
    # A sealed index must never become visible before its private source.
    prepared.sort(key=lambda item: item[1].name.endswith(".folds.sqlite3"))
    return bundle_id, prepared


def _restore_output(source, record, relative):
    # A bundle exported in an earlier layout (config/layout_aliases.yaml, e.g.
    # `B/exp09_data_efficiency/...`) lands in the current folders.
    moved = structure.translate_output(
        PurePosixPath(*relative.parts[1:]),
        legacy=relative.parts[0] == structure.LEGACY_OUTPUT_ROOT,
    )
    allowed_root = paths.outputs_dir().resolve()
    if moved and moved.parts[:2] == ("..", "archive"):
        # Only the trusted alias table can select the sibling archive.
        allowed_root = allowed_root.parent / "archive"
        destination = allowed_root.joinpath(*moved.parts[2:])
    else:
        destination = allowed_root.joinpath(*(moved.parts if moved else relative.parts[1:]))
    if relative.name == "frozen_revision.json" and relative.parts[-2] == "manifests":
        # A remote freeze is evidence, never authority to freeze this host.
        destination = (
            destination.parent / "imported_revisions"
            / f"frozen_revision__vsc_{record['sha256'][:12]}.json"
        )
    # Reject links that would redirect either destination tree.
    if not destination.resolve().is_relative_to(allowed_root):
        raise ValueError("Output destination escapes the local output folder")
    if relative.suffix == ".sqlite3" and relative.parts[-3:-1] == (
        "results",
        "evaluation",
    ):
        from decisionlift.evaluations.common.predictions import (
            merge as merge_evaluations,
        )

        status = merge_evaluations(source, destination)
        published = destination
    else:
        status, published = _publish_file(source, destination, staged_sha256=record["sha256"])
    if (
        relative.name == "token_audit.json"
        and relative.parts[-2] == "before_extraction"
    ):
        return status, published, destination
    return status, published, None


def import_bundle(bundle: Path) -> dict:
    """Preflight the whole bundle, then stage only one verified member at a time.

    Each dataset merge is one transaction. Retry after an interruption. Keep the
    original bundle and the per-dataset pre-merge backups until reconciliation.
    """
    if paths.on_cluster():
        raise RuntimeError("Bundle import is for the local repository, not VSC")
    root = transfer_dir()
    root.mkdir(parents=True, exist_ok=True)
    bundle = Path(bundle).resolve()
    with (
        file_lock(root / ".import.lock", timeout=1),
        staging_directory(root) as scratch,
        bundle.open("rb") as handle,
        zipfile.ZipFile(handle) as archive,
    ):
        handle.seek(0)
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        bundle_id, prepared = _preflight(archive, scratch)
        report = {
            "bundle_id": bundle_id,
            "bundle_sha256": checksum,
            "caches": [],
            "embedding_caches": [],
            "outputs": [],
        }
        token_report = None
        for record, relative in prepared:
            with _checked_member(archive, record, scratch) as source:
                if record["kind"] == "cache":
                    report["caches"].append(
                        merge_cache(
                            source,
                            paths.dataset_cache_path(relative.stem),
                            backup_dir=root / "cache_backups",
                            commit_unchanged=False,
                        )
                    )
                elif record["kind"] == "embedding_cache":
                    from decisionlift.features.extraction.text_embeddings import (
                        cache_path,
                        encoder_id_for_model,
                        merge,
                        validate,
                    )

                    encoder = validate(source)["encoder"]
                    encoder_id = encoder_id_for_model(encoder["model"], encoder["revision"])
                    report["embedding_caches"].append(
                        merge(source, cache_path(relative.stem, {"encoder_id": encoder_id}))
                    )
                else:
                    status, published, tokens = _restore_output(source, record, relative)
                    report["outputs"].append({"status": status, "path": str(published)})
                    if tokens is not None:
                        token_report = published, tokens
        if token_report:
            _combine_token_reports(*token_report)
        write_json(
            paths.manifests_dir("0") / "transfers" / f"import_{bundle_id}.json", report
        )
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    exporter = sub.add_parser("export")
    exporter.add_argument("--omit-token-counts", action="store_true",
                          help="Back up responses, features and reports without rebuildable token databases")
    importer = sub.add_parser("import")
    importer.add_argument("bundle", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        print(export_bundle(include_token_counts=not args.omit_token_counts), flush=True)
    else:
        print(json.dumps(import_bundle(args.bundle), indent=2), flush=True)


if __name__ == "__main__":
    main()
