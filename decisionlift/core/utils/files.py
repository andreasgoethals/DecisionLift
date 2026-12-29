"""Atomic output writes that tolerate transient Windows file-sharing conflicts."""

from __future__ import annotations

import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

_DEVICE_NAMES = frozenset({"AUX", "CON", "NUL", "PRN"} | {
    f"{kind}{i}" for kind in ("COM", "LPT") for i in range(1, 10)
})


def portable_identifier(value: str) -> bool:
    """Check a restricted ASCII identifier for path aliases on Windows and POSIX."""
    return (".." not in value and not value.endswith(".")
            and value.partition(".")[0].upper() not in _DEVICE_NAMES)


class ReplacementBlocked(PermissionError):
    """The completed output should remain available for manual recovery."""


def staging_parent(destination: Path) -> Path:
    """Keep transient files off synced volumes without losing atomic rename semantics."""
    from os import environ

    configured = environ.get("DECISIONLIFT_RELEASE_STAGING")
    if not configured:
        return destination
    root = Path(configured)
    if not root.is_absolute() or root.resolve() != root:
        raise ValueError("Expected an absolute external staging directory without links")
    root.mkdir(parents=True, exist_ok=True)
    if destination.stat().st_dev != root.stat().st_dev:
        raise ValueError("Release staging and destination must share a filesystem")
    return root


@contextmanager
def staging_directory(parent: Path):
    """Clean scratch space unless a completed replacement needs recovery."""
    import shutil

    stage = Path(tempfile.mkdtemp(dir=staging_parent(Path(parent)), prefix=".export-"))
    try:
        yield stage
    except ReplacementBlocked:
        raise
    except BaseException as original:
        try:
            shutil.rmtree(stage)
        except OSError as cleanup:
            original.add_note(f"Staging cleanup failed at {stage}: {cleanup}")
        raise
    else:
        shutil.rmtree(stage)


def atomic_replace(temporary: Path, path: Path, *, fresh_directory: bool = False) -> None:
    """Retry sharing violations and preserve a completed stage if publication stays blocked.

    A fresh directory is a nonempty export. Recheck its destination on every
    attempt. The rename also refuses to replace a concurrent nonempty directory.
    """
    for attempt in range(7):
        try:
            if fresh_directory:
                if os.path.lexists(path):
                    raise FileExistsError(path)
                os.rename(temporary, path)
            else:
                os.replace(temporary, path)
            return
        except PermissionError as exc:
            if attempt == 6:
                raise ReplacementBlocked(
                    f"Cannot replace {path}. Close any application locking it and retry. "
                    f"Any previous output is intact; the new content is saved at {temporary}."
                ) from exc
            time.sleep(min(0.1 * 2**attempt, 1.0))


@contextmanager
def atomic_output(path: Path, *, suffix: str = ".pending"):
    """Stage an atomic write and retain a completed copy on a sharing violation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    parent = staging_parent(path.parent)
    prefix = f".{path.name}." if parent == path.parent else ".write-"
    with tempfile.NamedTemporaryFile(dir=parent, prefix=prefix, suffix=suffix,
                                     delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        try:
            atomic_replace(temporary, path)
        except PermissionError:
            temporary = None  # atomic_replace names the completed recovery copy.
            raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def atomic_text(path: Path, text: str) -> None:
    """Avoid rewriting identical content, otherwise replace with a completed local file."""
    try:
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as existing:
                if existing.read() == text:
                    return
    except PermissionError:
        # An external reader may temporarily block reading as well as replacement.
        pass
    with atomic_output(path) as temporary:
        temporary.write_text(text, encoding="utf-8", newline="")
