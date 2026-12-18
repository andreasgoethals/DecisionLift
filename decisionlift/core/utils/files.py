"""Atomic output writes that tolerate transient Windows file-sharing conflicts."""

from __future__ import annotations

import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


class ReplacementBlocked(PermissionError):
    """The completed output should remain available for manual recovery."""


@contextmanager
def staging_directory(parent: Path):
    """Clean scratch space unless a completed replacement needs recovery."""
    import shutil

    stage = Path(tempfile.mkdtemp(dir=parent, prefix=".export-"))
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


def atomic_replace(temporary: Path, path: Path) -> None:
    """Retry sharing violations; retain both old output and recovery copy on failure."""
    for attempt in range(7):
        try:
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
    """Build one file beside its destination. Retain a complete copy on a sharing violation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=suffix,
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
