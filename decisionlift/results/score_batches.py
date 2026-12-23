"""One indexed JSON document per evaluation and component.

The first line holds names, lengths and hashes. The array contains each original
UTF-8 score verbatim. Readers can seek to one dataset without decoding its peers.
Logical paths and release checksums therefore survive a storage migration.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from decisionlift.core.utils.files import atomic_output

NAME = "@scores.json"  # '@' cannot start a dataset identifier.
_PREFIX = b'{"decisionlift.score_batch":1,"index":'
_END = b',"records":[\n'
_LIMIT = 4 << 20


def _header(entries):
    return _PREFIX + json.dumps(entries, separators=(",", ":")).encode() + _END


def _order(name):
    return name.casefold(), name


def _validate(entries):
    from decisionlift.results.schema import score_part

    if not isinstance(entries, list) or not entries:
        raise ValueError("Empty or invalid score index")
    result = {}
    seen = set()
    for entry in entries:
        if not isinstance(entry, list) or len(entry) != 3:
            raise ValueError("Bad score index row")
        name, size, digest = entry
        score_part(name)
        if (type(size) is not int or size < 2 or not isinstance(digest, str)
                or not re.fullmatch("[0-9a-f]{64}", digest) or name.casefold() in seen):
            raise ValueError(f"Invalid or duplicate score entry {name!r}")
        result[name] = size, digest
        seen.add(name.casefold())
    if list(result) != sorted(result, key=_order):
        raise ValueError("Unsorted score index")
    return result


def _index(handle, *, length=None):
    header = handle.readline(_LIMIT + 1)
    if len(header) > _LIMIT or not header.startswith(_PREFIX) or not header.endswith(_END):
        raise ValueError("Invalid score batch header")
    entries = json.loads(header[len(_PREFIX):-len(_END)])
    index = _validate(entries)
    size = len(header) + sum(length + 2 for length, _ in index.values()) + 1
    if length is None:
        length = os.fstat(handle.fileno()).st_size
    if header != _header(entries) or size != length:
        raise ValueError("Score batch length or index mismatch")
    return index


def packed(folder: Path) -> bool:
    path = folder / NAME
    if path.is_symlink() or folder.is_symlink() or folder.is_junction():
        raise ValueError(f"Redirected score component {folder}")
    if not path.exists():
        return False
    if not path.is_file() or any(p.name != NAME for p in folder.glob("*.json")):
        raise ValueError(f"Mixed or ambiguous score layout in {folder}")
    return True


def paths(folder: Path) -> list[Path]:
    if not packed(folder):
        return list(folder.glob("*.json"))
    with (folder / NAME).open("rb") as handle:
        return [folder / f"{name}.json" for name in _index(handle)]


def _read(folder, *, only=None):
    with (folder / NAME).open("rb") as handle:
        yield from _read_members(handle, folder, only=only)


def _read_members(handle, folder, *, only=None, length=None):
    index = _index(handle, length=length)
    for i, (name, (size, digest)) in enumerate(index.items()):
        if only is not None and name != only:
            handle.seek(size + 2, os.SEEK_CUR)
            continue
        data = handle.read(size)
        delimiter = b",\n" if i + 1 < len(index) else b"]}\n"
        if handle.read(len(delimiter)) != delimiter or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Damaged score batch member {folder}/{name}")
        yield name, data


def blob_digests(path: Path, data: bytes) -> dict[Path, str]:
    """Logical score hashes in a Git blob, verifying the batch's actual contents."""
    from io import BytesIO

    if path.name != NAME:
        return {path: hashlib.sha256(data).hexdigest()}
    return {path.with_name(f"{name}.json"): hashlib.sha256(raw).hexdigest()
            for name, raw in _read_members(BytesIO(data), path.parent, length=len(data))}


def read(path: Path) -> bytes:
    """Read a logical individual record, including legacy loose files."""
    if path.name != NAME and packed(path.parent):
        if path.suffix == ".json":
            for _, data in _read(path.parent, only=path.stem):
                return data
        raise FileNotFoundError(path)
    if path.is_symlink():
        raise ValueError(f"Redirected score file {path}")
    return path.read_bytes()


def members(folder: Path) -> dict[str, bytes]:
    """Read one component under its writer lock."""
    if packed(folder):
        return dict(_read(folder))
    values = {}
    for p in folder.glob("*.json"):
        if p.is_symlink() or not p.is_file():
            raise ValueError(f"Redirected or invalid score file {p}")
        values[p.stem] = p.read_bytes()
    return values


def check_path(path: Path, data: bytes):
    from decisionlift.results.schema import ScoreRecord

    record = ScoreRecord.from_dict(json.loads(data.decode("utf-8")))
    if tuple(record.path(Path()).parts) != path.parts[-4:]:
        raise ValueError(f"Score identity differs from logical path {path}")
    return record


def publish(folder: Path, values: dict[str, bytes]) -> None:
    """Replace one complete batch atomically. Caller owns the component lock."""
    if not packed(folder) and any(folder.glob("*.json")):
        raise ValueError(f"Cannot shadow loose scores in {folder}")
    entries = [[k, len(values[k]), hashlib.sha256(values[k]).hexdigest()]
               for k in sorted(values, key=_order)]
    _validate(entries)
    header = _header(entries)
    if len(header) > _LIMIT:
        raise ValueError("Score index too large")
    with atomic_output(folder / NAME) as tmp, tmp.open("wb") as stream:
        stream.write(header)
        for i, (name, _, _) in enumerate(entries):
            if i:
                stream.write(b",\n")
            stream.write(values[name])
        stream.write(b"]}\n")


def migrate(suite: str, source: Path, destination: Path) -> int:
    """Copy current scores into a disjoint tree and verify every member on disk.

    Works offline with a quiescent source. No source deletion, summary regeneration,
    or overwrite of a conflicting destination. Resume after an interrupted copy.
    """
    from decisionlift.results import store
    from decisionlift.results.schema import score_part

    score_part(suite)
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError("Choose disjoint score roots")
    original = store.record_files(suite, source)
    if not original:
        raise ValueError("No current scores")
    for folder in dict.fromkeys(p.parent for p in original):
        target = destination / folder.relative_to(source)
        if target.resolve() != target or folder.resolve() != folder:
            raise ValueError("Redirected score folder")
        values = members(folder)
        for name, data in values.items():
            check_path(folder / f"{name}.json", data)
        with store.component_lock(destination, target):
            if (target / NAME).exists():
                if members(target) != values:
                    raise ValueError(f"Conflicting score batch in {target}")
            else:
                publish(target, values)
            if members(target) != values:
                raise ValueError(f"Score round trip failed for {target}")
    current = store.record_files(suite, destination)
    if [p.relative_to(destination) for p in current] != [p.relative_to(source) for p in original]:
        raise ValueError("Score inventory changed during migration")
    return len(current)
