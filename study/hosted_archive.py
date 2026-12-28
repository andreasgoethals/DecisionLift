"""Publish a verified, private, lossless checkpoint of one activated hosted release."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import zipfile
from pathlib import Path, PurePosixPath
from uuid import uuid4

from decisionlift.api import atomic_replace, file_sha256, hosted_release, paths, timing_journal
from study.hosted_campaign import Campaign, read_plan, selected_inputs
from study.hosted_workspace import (
    ARCHIVE_SCHEMA,
    _regular,
    _release_files,
    _roots,
    _verify_sqlite,
    archive_path,
)


def _members(campaign):
    # The binding file in the checkout stores only a digest. A restore also
    # needs the matching activation receipt, independent of the active disk.
    yield campaign.root.parents[2] / "activation.json"
    yield from _release_files(campaign.root)
    for group, item, _ in campaign._ledgers():
        journal = campaign.journal(group, item)
        if journal.path.exists():
            summary = journal.path.with_suffix(".json")
            if not summary.is_file() or json.loads(summary.read_bytes()) != journal.summary():
                raise ValueError("Timing evidence has changed. Run refresh-receipts before publication")
            yield journal.path
            yield summary


def _historical_timings(campaign):
    """Include the immutable per-dispatch journals used before resumable timing.

    The log ties a run to this release. Derive filenames under known roots. An
    absolute path inside a logged summary is evidence, never a path to open.
    """
    log = campaign.root / "dispatch.log"
    if not log.exists():
        return
    _regular(log)
    seen = set()
    provider = campaign.model.name
    datasets = {item["dataset_id"] for item in campaign.panel}
    with log.open("rb") as stream:
        for line in stream:
            if b'"timing"' not in line:
                continue
            entry = json.loads(line)
            if entry.get("event") != "dispatch_finished":
                continue
            recorded = entry["timing"]
            if "hosted_review" in recorded["context"]:
                continue  # Cumulative journal already included with the release.
            run = recorded["run_id"]
            if (not re.fullmatch("[a-f0-9]{32}", run) or run in seen or recorded["name"] != provider
                    or any(row["stage"] == "api_request" and row["dataset_id"] not in datasets
                           for row in recorded["stages"])):
                raise ValueError("Invalid historical timing identity")
            seen.add(run)
            yield from _historical_pair(campaign, recorded)


def _historical_pair(campaign, recorded):
    provider, run = campaign.model.name, recorded["run_id"]
    filename = f"{provider}_{run}.sqlite3"
    history = campaign.timings / "history"
    for phase in ("feature_creation", "A2"):
        # A restore supplies the pair under history, even on a different computer.
        location = history if (history / phase / filename).exists() else None
        journal = timing_journal(provider, phase=phase, run_id=run, context=recorded["context"],
                                 resume=True, workspace=location)
        if not journal.path.exists():
            continue
        summary = (history / phase if location else paths.manifests_dir(phase) / "timings")
        summary = summary / journal.path.with_suffix(".json").name
        _regular(summary)
        actual = journal.summary()
        actual["database"] = recorded["database"]
        if actual != recorded or json.loads(summary.read_bytes()) != recorded:
            raise ValueError("Historical timing differs from its dispatch record")
        for path in (journal.path, summary):
            yield path, f"timings/history/{phase}/{path.name}"
        return
    raise ValueError(f"Restore historical timing for {provider} run {run}")


def _entries(campaign, work):
    for path in _members(campaign):
        yield path, path.relative_to(work).as_posix()
    yield from _historical_timings(campaign)


def verify(path: Path, *, expected=None):
    """Stream every member. A ZIP that merely opens is not a recovery receipt."""
    _regular(path)
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("archive.json"))
        if manifest["schema"] != ARCHIVE_SCHEMA or (expected is not None and expected != manifest):
            raise ValueError("Unexpected archive manifest")
        files = manifest["files"]
        for name in files:
            entry = PurePosixPath(name)
            if (not entry.parts or entry.is_absolute() or ".." in entry.parts or "\\" in name
                    or ":" in name or entry.as_posix() != name):
                raise ValueError("Invalid archive entry")
        names = archive.namelist()
        if (not files or len(names) != len(files) + 1 or len({n.casefold() for n in names}) != len(names)
                or set(names) != set(files) | {"archive.json"}):
            raise ValueError("Archive inventory mismatch")
        for name, info in files.items():
            if archive.getinfo(name).file_size != info["size"]:
                raise ValueError("Invalid archive entry")
            with archive.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
                    raise ValueError("Archive checksum mismatch")
    return manifest


def _check_previous(target, prior_sha, report):
    if not os.path.lexists(target) and prior_sha is None:
        return
    _regular(target)
    if not prior_sha or prior_sha != file_sha256(target):
        raise FileExistsError("Verify the current archive before replacing it")
    previous = verify(target)
    before = previous["usage"]
    if before["approval"] != report["approval"]:
        raise ValueError("Never replace an archive for a different review")
    for section in ("datasets", "replays"):
        for dataset, counts in before[section].items():
            current = report[section][dataset]
            if (any(current[k] < counts[k] for k in ("completed", "attempts", "input_tokens", "output_tokens"))
                    or current["spent_usd"] + 1e-10 < counts["spent_usd"]):
                raise ValueError("The live ledger is older than its archive")
    return previous


def _check_preserved(previous, current):
    for name, info in (previous or {}).items():
        if name not in current:
            raise ValueError("A previous archive member is missing")
        entry = PurePosixPath(name)
        fixed = entry.name in {"activation.json", "review.json", "pilot.json"} or entry.parent.name in {"reconciliations", "pilots"}
        if (fixed or name.startswith("timings/history/")) and current[name] != info:
            raise ValueError("An archived review, pilot or billing receipt changed")


def publish(campaign, *, prior_sha=None):
    """Stage off sync, preserving the previous checkpoint if validation fails."""
    _, work = _roots()
    base, timings = paths.hosted_paths(request_only=campaign.model.request_only)
    if (timings is None or timings != campaign.timings or campaign.root.parents[1] != base
            or campaign.root.resolve() != campaign.root or not campaign.root.is_dir()):
        raise ValueError("Choose an existing active campaign in the verified workspace")
    target = archive_path(campaign.root)
    folder = target.parent
    if folder.resolve() != folder:
        raise ValueError("Unexpected archive destination")
    folder.mkdir(exist_ok=True)
    if folder.stat().st_dev != work.stat().st_dev:
        raise ValueError("Atomic publication requires the workspace and checkout on the same volume")
    with campaign.locked():
        usage = campaign.report()
        receipt = campaign.root / "usage.json"
        if usage["totals"]["unresolved"] or usage["totals"]["held_usd"]:
            raise ValueError("Resolve outstanding provider charges before publication")
        if not receipt.is_file() or usage != json.loads(receipt.read_bytes()):
            raise ValueError("Resolve the discrepancy with the usage receipt using refresh-receipts before publication")
        previous = _check_previous(target, prior_sha, usage)
        manifest = {"schema": ARCHIVE_SCHEMA, "usage": usage, "files": {}, "timed_api_requests": 0}
        sources = {}
        for path, name in _entries(campaign, work):
            _regular(path)
            if path.suffix == ".sqlite3":
                _verify_sqlite(path)
            if name.startswith("timings/") and path.suffix == ".json":
                manifest["timed_api_requests"] += sum(
                    row["observations"] for row in json.loads(path.read_bytes())["stages"]
                    if row["stage"] == "api_request"
                )
            if name in sources:
                raise ValueError("Duplicate archive member")
            sources[name] = path
            manifest["files"][name] = dict(size=path.stat().st_size, sha256=file_sha256(path))
        _check_preserved(previous["files"] if previous else None, manifest["files"])
        if previous == manifest:
            checksum = prior_sha
        else:
            checksum = _install(work, target, manifest, sources, prior_sha)
        if file_sha256(target) != checksum:
            raise ValueError("Published archive does not match the verified stage")
        return {"path": str(target), "sha256": checksum, "bytes": target.stat().st_size,
                "files": len(manifest["files"]), "completed": usage["totals"]["completed"],
                "attempts": usage["totals"]["attempts"], "timed_api_requests": manifest["timed_api_requests"]}


def _install(work, target, manifest, sources, prior_sha):
    """Stream changed releases off sync and confirm each byte before replacing the archive."""
    stage = work / f"release-{uuid4().hex}.partial"
    try:
        with zipfile.ZipFile(stage, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            for name, path in sources.items():
                archive.write(path, name)
            archive.writestr("archive.json", json.dumps(manifest, sort_keys=True))
        verify(stage, expected=manifest)
        checksum = file_sha256(stage)
        if (file_sha256(target) if os.path.lexists(target) else None) != prior_sha:
            raise ValueError("Archive changed during publication")
        atomic_replace(stage, target)
        return checksum
    except Exception as error:
        if stage.is_file():
            error.add_note(f"Unpublished checkpoint retained for inspection at {stage}")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider")
    parser.add_argument("settings", help="Full 64-digit settings digest from the campaign root")
    parser.add_argument("--prior-sha256", help="Only when updating a previously verified checkpoint")
    parser.add_argument("--request-only", action="store_true")
    args = parser.parse_args()
    if (not re.fullmatch("[a-z][a-z0-9_]*", args.provider) or not re.fullmatch("[a-f0-9]{64}", args.settings)):
        parser.error("Use an existing provider name and full settings digest")
    base, _ = paths.hosted_paths(request_only=args.request_only)
    location = base / args.provider / args.settings / "review.json"
    _regular(location)
    plan = json.loads(location.read_bytes())["plan"]
    model, limits = read_plan(plan)
    with hosted_release(model):
        campaign = Campaign(plan, model, limits, selected_inputs())
        if campaign.root != location.parent:
            raise ValueError("Review does not match the selected release")
        print(json.dumps(publish(campaign, prior_sha=args.prior_sha256)))


if __name__ == "__main__":
    main()
