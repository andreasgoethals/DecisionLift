"""Move active hosted I/O off synchronized storage without retiring the source.

Run once from the study's registered development environment while all producers
and recovery tools are stopped. The new ledgers are active only after publication
of a verified checkout binding. Failed staging trees remain available for review.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import zipfile
from contextlib import ExitStack, closing
from pathlib import Path
from uuid import uuid4

from decisionlift.api import (
    atomic_replace,
    digest,
    file_lock,
    file_sha256,
    paths,
    timing_journal,
    write_json,
)

_NAMES = ("hosted", "hosted_unverified")
ARCHIVE_SCHEMA = "decisionlift.hosted-archive.v1"


def archive_path(release: Path) -> Path:
    return paths.hosted_archive_dir() / f"{release.parent.name}-{release.name}.zip"


def archived_usage(release: Path):
    """Guard against restoring a coherent but older copy of the entire working directory."""
    archive = archive_path(release)
    if not os.path.lexists(archive):
        return None
    _regular(archive)
    with zipfile.ZipFile(archive) as checkpoint:
        manifest = json.loads(checkpoint.read("archive.json"))
    if manifest.get("schema") != ARCHIVE_SCHEMA:
        raise ValueError("Check the hosted checkpoint format before resuming")
    return manifest["usage"]


def _regular(path: Path):
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Expected an unlinked file in hosted storage: {path.name}")


def _verify_sqlite(path: Path):
    _regular(path)
    for suffix in ("-wal", "-shm", "-journal"):
        if path.with_name(path.name + suffix).exists():
            raise ValueError("Close or recover the SQLite writer before copying")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("Failed SQLite verification")
        # A valid SQLite file and unchanged bill can still hide a damaged answer.
        # Only completed rows must have reached the verified response cache.
        if db.execute("SELECT 1 FROM sqlite_schema WHERE name='extraction_jobs'").fetchone():
            bad = db.execute("""
                SELECT 1 FROM extraction_jobs j LEFT JOIN responses r USING (request_key)
                WHERE j.status = 'completed' AND (
                    r.kind IS NOT 'verified_response' OR j.raw_response_json IS NULL
                    OR r.response_json IS NOT j.raw_response_json
                ) LIMIT 1
            """).fetchone()
            if bad:
                raise ValueError("Verified response differs from the original hosted reply")


def _release_files(source: Path):
    """Include the whole private release except ephemeral locks. Reject unfamiliar additions."""
    if source.resolve() != source or not source.is_dir():
        raise ValueError("Unexpected hosted source directory")
    for path in sorted(source.rglob("*")):
        if path.resolve() != path or path.is_symlink() or path.is_junction():
            raise ValueError("Unexpected link under hosted storage")
        if path.is_dir() or path.suffix == ".lock":
            continue
        if path.suffix not in {".log", ".sqlite3", ".json", ".csv"}:
            raise ValueError(f"Review unexpected hosted file before proceeding: {path.name}")
        yield path


def _active_files(base: Path):
    """Only copy timing evidence bound to a campaign, never unrelated study outputs."""
    for name in _NAMES:
        source = base / name
        if not source.exists():
            continue
        for path in _release_files(source):
            yield path, path.relative_to(base)
        for review in source.glob("*/*/review.json"):
            model = paths.output_component(review.parent.parent.name)
            content = json.loads(review.read_bytes())
            key = digest(content)
            if review.parent.name != digest(content["settings"]) or content["settings"]["provider"] != model:
                raise ValueError("Mismatched hosted review")
            for item in content["inputs"]:
                for phase in ("feature_creation", "A2"):
                    scope = {"hosted_review": key, "dataset_id": item["dataset_id"], "phase": phase}
                    journal = timing_journal(model, phase=phase, run_id=digest(scope)[:32], context=scope, resume=True)
                    summary = paths.manifests_dir(phase) / "timings" / journal.path.with_suffix(".json").name
                    for path in (journal.path, summary):
                        if path.exists():
                            yield path, Path("timings") / phase / path.name


def _copy_verified(src: Path, dest: Path):
    _regular(src)
    if src.suffix == ".sqlite3":
        _verify_sqlite(src)
    checksum = file_sha256(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as reader, dest.open("xb") as writer:
        shutil.copyfileobj(reader, writer, length=1 << 20)
        writer.flush()
        os.fsync(writer.fileno())
    if file_sha256(dest) != checksum or file_sha256(src) != checksum:
        raise ValueError(f"Source changed or copy failed: {src.name}")
    if dest.suffix == ".sqlite3":
        _verify_sqlite(dest)
    return dict(sha256=checksum, size=dest.stat().st_size)


def _roots():
    work = Path(os.environ.get("PROJECT_WORK_DIR", ""))
    repo = paths.REPO_ROOT
    if (paths.on_cluster() or not work.is_absolute() or work.resolve() != work
            or work.is_relative_to(repo) or repo.is_relative_to(work)
            or paths.staging_override() is not None):
        raise ValueError("Use a registered local development workspace outside the checkout")
    owner = work / ".project-root"
    _regular(owner)
    if Path(owner.read_text(encoding="utf-8").strip()) != repo:
        raise ValueError("Workspace belongs to another checkout")
    source = repo / "data"
    if source.resolve() != source or any(paths.jev_cache_path(name) != source / name for name in _NAMES):
        raise ValueError("Select the original local checkout before moving hosted work")
    return source, work / "campaigns"


def activate():
    """Publish exactly once. Never overwrite an existing workspace or retained source."""
    source, target = _roots()
    marker = source / ".hosted-workspace"
    if not marker.exists() and any(paths.hosted_archive_dir().glob("*.zip")):
        raise ValueError("Restore the hosted workspace binding and archived ledgers before activation")
    with file_lock(target.parent / ".campaigns.lock", timeout=1), ExitStack() as locks:
        if target.exists() or marker.exists() or target.is_symlink() or marker.is_symlink():
            raise ValueError("A workspace or binding already exists, verify it before any recovery")
        providers = sorted(p for n in _NAMES for p in (source / n).glob("*") if p.is_dir())
        for folder in providers:
            if folder.resolve() != folder:
                raise ValueError("Unexpected hosted campaign link")
            locks.enter_context(file_lock(folder / "campaign.lock", timeout=1))
        # Recovery tools take the matching per-dataset lock without the campaign lock.
        for folder in providers:
            for path in sorted(folder.rglob("*.sqlite3")):
                _regular(path)
                locks.enter_context(file_lock(path.with_suffix(".extraction.lock"), timeout=1))
        pending = target.with_name(f"campaigns-pending-{uuid4().hex}")
        pending.mkdir()
        for name in (*_NAMES, "timings"):
            (pending / name).mkdir()
        files = {}
        for src, relative in _active_files(source):
            dest = pending / relative
            record = _copy_verified(src, dest)
            if relative.parts[0] == "timings" and dest.suffix == ".json":
                summary = json.loads(dest.read_bytes())
                summary["database"] = str((target / relative).with_suffix(".sqlite3"))
                write_json(dest, summary)
                if json.loads(dest.read_bytes()) != summary:
                    raise ValueError("Timing summary could not be relocated")
                record["relocated_sha256"] = file_sha256(dest)
            files[relative.as_posix()] = record
        if set(files) != {p.as_posix() for _, p in _active_files(source)}:
            raise ValueError("Hosted files changed during activation")
        manifest = write_json(pending / "activation.json", dict(schema="decisionlift.hosted-work.v1", files=files))
        binding = file_sha256(manifest)
        atomic_replace(pending, target, fresh_directory=True)
        source.mkdir(exist_ok=True)
        with marker.open("x", encoding="ascii") as f:
            f.write(binding)
            f.flush()
            os.fsync(f.fileno())
        for name in _NAMES:
            root, timings = paths.hosted_paths(request_only=name == "hosted_unverified")
            if root != target / name or timings != target / "timings":
                raise ValueError("Hosted workspace did not activate")
        return {"files": len(files), "bytes": sum(v["size"] for v in files.values()), "receipt": binding}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("activate",))
    args = parser.parse_args()
    print(json.dumps(activate()))
