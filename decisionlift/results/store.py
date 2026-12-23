"""Layer 2 of the results: scores keyed by suite, evaluation, component and dataset.

The three result layers:

1. Artifacts (large): per-dataset SQLite response stores, their Parquet exports and the
   out-of-fold prediction Parquet files (`decisionlift.results.artifacts`), each folder with a
   checksum manifest. They live on the durable storage of the platform.
2. Score records (this module): one indexed JSON file per component and evaluation.
   Each dataset keeps its own `decisionlift.score/1` record, tracked in Git.
3. Summaries (`decisionlift.results.summaries`): Parquet and CSV tables rebuilt from layer 2,
   never edited by hand.

Writing a record never deletes one. An identical record is left alone; a compatible record
(same schema, evaluation and version, suite, component, dataset revision and source commit)
is merged; anything else (another version, a rerun at another commit, conflicting content) is
refused unless the caller asks to supersede it, in which case the prior record is archived in
`results/<suite>/superseded/...` with a timestamped name.

`_all` is the reserved dataset name of a component-level record whose values are not per
dataset (for example a gate acceptance or extraction compute over the whole suite).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from decisionlift.core.utils import paths
from decisionlift.core.utils.files import atomic_output
from decisionlift.core.utils.locking import file_lock
from decisionlift.results import score_batches
from decisionlift.results.schema import MergeError, ScoreRecord

#: Dataset name of a component-level record (values over the whole suite, not per dataset).
ALL_DATASETS = "_all"
#: Folders of `results/<suite>/` that never hold current score records.
RESERVED = ("prepared", "superseded", "summaries", "artifacts", "site", "receipts")
WRITE_STATUSES = ("written", "unchanged", "merged", "superseded")


def default_root() -> Path:
    """The tracked score-record root of the checkout: `<repo>/results`."""
    return paths.REPO_ROOT / "results"


def suite_root(suite: str, root: Path | None = None) -> Path:
    return Path(root or default_root()) / suite


def summaries_dir(suite: str, root: Path | None = None) -> Path:
    return suite_root(suite, root) / "summaries"


def artifacts_dir(suite: str, root: Path | None = None) -> Path:
    """`results/<suite>/artifacts/`: responses, predictions and content-addressed evidence."""
    return suite_root(suite, root) / "artifacts"


def installed_predictions(suite: str, root: Path, evaluation: str) -> Path | None:
    """A downloaded release takes precedence over unrelated working predictions."""
    folder = artifacts_dir(suite, root) / "predictions"
    return folder if (folder / evaluation).is_dir() else None


def response_index_path(suite: str, root: Path | None = None) -> Path:
    """The one tracked response index of a suite: `results/<suite>/response-index.json`."""
    return suite_root(suite, root) / "response-index.json"


def _record_folders(suite, root, *, evaluation=None, component=None):
    base = suite_root(suite, root)
    if not base.is_dir():
        return []
    found = []
    for evaluation_dir in (p for p in base.iterdir() if p.is_dir() and p.name not in RESERVED):
        if evaluation is not None and evaluation_dir.name != evaluation:
            continue
        for component_dir in (p for p in evaluation_dir.iterdir() if p.is_dir()):
            if component is not None and component_dir.name != component:
                continue
            found.append(component_dir)
    return sorted(found, key=lambda p: (p.as_posix().casefold() + "/", p.as_posix()))


def _path_order(path):
    # Path ordering differs between NTFS and POSIX, including the reserved _all row.
    return path.as_posix().casefold(), path.as_posix()


def record_files(suite: str, root: Path | None = None, *, evaluation: str | None = None,
                 component: str | None = None) -> list[Path]:
    """Logical record paths. Use record_bytes or ScoreRecord.read for either layout."""
    folders = _record_folders(suite, root, evaluation=evaluation, component=component)
    return sorted((p for folder in folders for p in score_batches.paths(folder)), key=_path_order)


def iter_record_bytes(suite: str, root: Path | None = None, **selection) -> Iterator[tuple[Path, bytes]]:
    """Read each component once, preserving the logical filename order on all platforms."""
    for folder in _record_folders(suite, root, **selection):
        if score_batches.packed(folder):
            members = score_batches.members(folder)
            for path in sorted((folder / f"{name}.json" for name in members), key=_path_order):
                yield path, members[path.stem]
            del members
        else:
            for path in sorted(folder.glob("*.json"), key=_path_order):
                yield path, record_bytes(path)


def record_bytes(path: Path) -> bytes:
    """Original, individually hashed bytes of a logical score."""
    return score_batches.read(Path(path))


def record_sha256(path: Path) -> str:
    return hashlib.sha256(record_bytes(path)).hexdigest()


def component_lock_path(root: Path, folder: Path) -> Path:
    """Serialise concurrent dataset writes to the same component."""
    key = folder.relative_to(root).as_posix().casefold().encode()
    return lock_path(root, hashlib.sha256(key).hexdigest())


def component_lock(root: Path, folder: Path):
    return file_lock(component_lock_path(root, folder))


def iter_records(suite: str, root: Path | None = None, **selection) -> Iterator[tuple[Path, ScoreRecord]]:
    for path, data in iter_record_bytes(suite, root, **selection):
        yield path, ScoreRecord.from_dict(json.loads(data.decode("utf-8")))


def _stamp(record: ScoreRecord) -> str:
    created = "".join(c for c in record.provenance.created if c.isalnum())[:16] or "undated"
    body = json.dumps(record.to_dict(), sort_keys=True).encode()
    return f"{created}_{hashlib.sha256(body).hexdigest()[:10]}"


def superseded_path(record: ScoreRecord, root: Path) -> Path:
    base = Path(root) / record.suite / "superseded" / record.evaluation / record.component.name
    return base / f"{record.dataset.name}.{_stamp(record)}.json"


def write_record(record: ScoreRecord, root: Path | None = None, *, supersede: bool = False,
                 dry_run: bool = False, archive: bool = True) -> tuple[Path, str]:
    """Write one record; returns `(path, status)` with status in `WRITE_STATUSES`.

    A record with the same identity (schema, evaluation and version, suite, component,
    dataset revision) from the same source commit merges with the stored one. Anything that
    cannot merge (another identity, another source commit, conflicting configurations) is
    refused with `MergeError` unless `supersede` is set; the prior record is then archived under
    `superseded/` (with `archive=False`, used only by migrations of version-controlled
    records, the old file is replaced and Git history keeps it).

    Locks live in the one ignored `<root>/.locks/` folder, never inside a suite bundle; they
    are never unlinked, because removing a POSIX record-lock file breaks mutual exclusion
    between processes that already opened it (`decisionlift.core.utils.locking`).
    """
    root = Path(root or default_root())
    target = record.path(root)
    if dry_run:
        return _write_locked(record, root, target, supersede, archive, dry_run=True)
    with component_lock(root, target.parent):
        return _write_locked(record, root, target, supersede, archive, dry_run=False)


def lock_path(root: Path, name: str) -> Path:
    """The lock file of one named resource under a results root (outside every suite bundle)."""
    return Path(root) / ".locks" / f"{name}.lock"


def _write_locked(record, root, target, supersede, archive, *, dry_run):
    from decisionlift.results.schema import validate

    folder = target.parent
    if root.is_symlink() or root.is_junction() or folder.resolve() != root.resolve() / folder.relative_to(root):
        raise ValueError(f"Redirected score folder {folder}")
    batched = score_batches.packed(folder) or not any(folder.glob("*.json"))

    def save(item):
        if not batched:
            item.write(root)
            return
        validate(item.to_dict())
        values = score_batches.members(folder)
        values[item.dataset.name] = (json.dumps(item.to_dict(), indent=1, allow_nan=False) + "\n").encode()
        score_batches.publish(folder, values)

    try:
        prior = record_bytes(target)
    except FileNotFoundError:
        if not dry_run:
            save(record)
        return target, "written"
    stored = score_batches.check_path(target, prior)
    if stored.to_dict() == record.to_dict():
        return target, "unchanged"
    reason = ("holds a record of another schema, evaluation, component or dataset version"
              if stored.identity != record.identity else None)
    if reason is None:
        try:
            merged = stored.merge(record)
        except MergeError as exc:
            reason = f"cannot merge with the stored record ({exc})"
        else:
            # Rescoring the same predictions adds nothing: keep the stored record (and its
            # creation time) byte for byte, so its hash and any verification remain valid.
            if replace(merged, provenance=replace(merged.provenance, created=stored.provenance.created)
                       ).to_dict() == stored.to_dict():
                return target, "unchanged"
            if not dry_run:
                save(merged)
            return target, "merged"
    if not supersede:
        raise MergeError(f"{target} {reason}; rerun with --supersede (supersede=True) to replace it "
                         f"and move the stored record under superseded/")
    if not dry_run:
        if archive:
            destination = superseded_path(stored, root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and destination.read_bytes() != prior:
                raise FileExistsError(f"Superseded copy differs: {destination}")
            if not destination.exists():
                with atomic_output(destination) as tmp:
                    tmp.write_bytes(prior)
        save(record)
    return target, "superseded"


def now_utc() -> str:
    return datetime.now(UTC).isoformat()
