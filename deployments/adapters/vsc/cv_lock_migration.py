"""Offline CV lock cutover for a single DecisionLift output tree.

Preview first with --output-root /.../DecisionLift/output. Stop writers and
recovery jobs, then repeat with --apply --writers-stopped. Use --rollback
before resuming an old release. Never run during publication or scheduling.
"""

import argparse
import errno
import json
import os
import re
import stat
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from decisionlift.core import registry
from decisionlift.core.utils import paths
from decisionlift.core.utils.locking import _thread_mutex, file_lock
from decisionlift.evaluations.common.cv_lock import EMPTY, HEADER, SLOTS, _region, locked_ranges
from decisionlift.platform.vsc.maintenance import reject_links, require_idle_vsc

# Exact predictor-contract fixtures produced by evaluations/contracts/fixtures.py.
_FIXTURES = {f"EXP0_PREDICTOR_{name}" for name in (
    "binary", "multiclass", "regression", "wide_multiclass", "wide_multiclass_10", "wide_multiclass_tabstar",
)}


@contextmanager
def _legacy_slot(path):
    """Inspect through the locked descriptor, never a second POSIX open/close."""
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != 1
            or not re.fullmatch(r"[0-9]{4}\.lock", path.name) or int(path.stem) >= SLOTS):
        raise ValueError(f"Unrecognized legacy CV slot: {path}")
    mutex = _thread_mutex(path)
    if not mutex.acquire(blocking=False):
        raise TimeoutError(f"Active CV slot: {path}")
    try:
        with path.open("r+b", buffering=0) as handle:
            try:
                _region(handle, 0, 1)
            except OSError as exc:
                if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                    raise
                raise TimeoutError(f"Active CV slot: {path}") from exc
            if not os.path.samestat(info, os.fstat(handle.fileno())) or handle.read(2) != b"0":
                raise ValueError(f"Unexpected legacy CV contents: {path}")
            yield
    finally:
        mutex.release()


@contextmanager
def _checked(path):
    """Bound open files to one dataset and require exclusive ownership of all its slots."""
    reject_links(path)
    info = path.lstat()
    if path.is_mount():
        raise ValueError(f"Mounted CV lock namespace: {path}")
    if stat.S_ISDIR(info.st_mode):
        with ExitStack() as stack:
            bitmap = bytearray(EMPTY)
            for slot in sorted(path.iterdir()):
                stack.enter_context(_legacy_slot(slot))
                bitmap[int(slot.stem)] = ord("1")
            yield True, bytes(bitmap)
    else:
        with locked_ranges(path) as handle:
            handle.seek(len(HEADER))
            bitmap = handle.read()
            if len(bitmap) != SLOTS or set(bitmap) - {48, 49}:
                raise ValueError(f"Unrecognized CV slot map: {path}")
            yield False, bitmap


def _build(path, legacy, bitmap):
    if legacy:
        path.mkdir()
        for index, value in enumerate(bitmap):
            if value == ord("1"):
                with (path / f"{index:04d}.lock").open("xb") as slot:
                    slot.write(b"0")
    else:
        with path.open("xb") as handle:
            handle.write(HEADER + bitmap)
            handle.flush()
            os.fsync(handle.fileno())


def _rename(source, target):
    """Retry transient Windows reader contention without ever replacing another entry."""
    original = source.lstat()
    for attempt in range(7):
        try:
            source.rename(target)
            return
        except PermissionError as exc:
            if (getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 6
                    or target.exists() or target.is_symlink()
                    or not os.path.samestat(original, source.lstat())):
                raise
            time.sleep(0.02 * 2**attempt)
            if target.exists() or target.is_symlink() or not os.path.samestat(original, source.lstat()):
                raise


def _switch(path, legacy, bitmap):
    # Keep both versions on the same filesystem through verification. An interrupted
    # switch leaves a visible pending directory that blocks workers and maintenance.
    pending = path.with_name(f".{path.name}.cutover.pending")
    pending.mkdir()
    previous, proposed = pending / "previous", pending / "proposed"
    original = path.lstat()
    try:
        _build(proposed, not legacy, bitmap)
        with _checked(proposed) as new, _checked(path) as old:
            if new != (not legacy, bitmap) or old != (legacy, bitmap):
                raise ValueError(f"CV lock inventory changed during cutover: {path}")
            if os.name != "nt":
                path.rename(previous)  # Keep POSIX locks through detachment.
        if os.name == "nt":
            _rename(path, previous)  # Windows cannot rename our open files.
        if not os.path.samestat(original, previous.lstat()) or path.exists() or path.is_symlink():
            raise RuntimeError(f"CV lock namespace changed during cutover: {path}")
        _rename(proposed, path)
        with _checked(path) as new, _checked(previous) as old:
            if new != (not legacy, bitmap) or old != (legacy, bitmap):
                raise ValueError(f"CV lock cutover verification failed: {path}")
        if legacy:
            for index, value in enumerate(bitmap):
                if value == ord("1"):
                    (previous / f"{index:04d}.lock").unlink()
            previous.rmdir()
        else:
            previous.unlink()
        pending.rmdir()
    except BaseException as exc:
        exc.add_note(f"Keep writers stopped and inspect recovery files in {pending}")
        raise


def _inventory(root):
    known = registry.datasets(selected=True)
    results = {}
    for phase in ("0", "B0", "B1", "B2", "B3", "B4", "B5", "B6"):
        folder = reject_links(root / paths.result_relative(phase) / "cv_locks")
        if not folder.exists():
            continue
        if not folder.is_dir() or folder.is_mount():
            raise ValueError(f"Invalid CV lock folder: {folder}")
        for path in sorted(folder.iterdir()):
            # The original flat phase-0 lock pool is independent of dataset slots.
            if phase == "0" and re.fullmatch(r"[0-9]{4}\.lock", path.name):
                info = path.lstat()
                if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    continue
            if path.name not in known and not (phase in {"0", "B0"} and path.name in _FIXTURES):
                raise ValueError(f"Unrecognized CV namespace or incomplete cutover: {path}")
            with _checked(path) as record:
                results[path] = record
    return results


def migrate(output_root, *, apply=False, writers_stopped=False, rollback=False):
    root = reject_links(Path(output_root).absolute())
    if (not root.is_dir() or root.name != paths.OUTPUT_DIR_NAME or root.parent.name != paths.PROJECT_NAME
            or ".." in root.parts or root.is_mount()):
        raise ValueError("Select exactly one DecisionLift/output directory")
    if apply and not writers_stopped:
        raise ValueError("Explicit --writers-stopped is required for cutover")
    with ExitStack() as locks:
        if paths.on_cluster():
            from decisionlift.platform.vsc.scratch_stage import roots, workspace_lease

            durable = paths.durable_project_override()
            if durable is None:
                raise ValueError("Missing durable allocation")
            if root.parent != durable / paths.PROJECT_NAME:
                _, work = roots(root.parent.parent.name)
                if work != root.parent:
                    raise ValueError("Expected the configured PROJECT or a native scratch workspace")
                if apply:
                    locks.enter_context(workspace_lease(work))
            if apply:
                require_idle_vsc(allow_current=True)
        if apply:
            locks.enter_context(file_lock(reject_links(root.parent / ".maintenance.lock"), timeout=0))
        before = _inventory(root)
        expected = {path: (rollback, bitmap) for path, (_, bitmap) in before.items()}
        changes = [path for path in before if before[path] != expected[path]]
        if apply:
            for path in changes:
                _switch(path, *before[path])
            if _inventory(root) != expected:
                raise ValueError("Final CV lock inventory differs from the verified plan")

    def files(data):
        return sum(bitmap.count(b"1") if legacy else 1 for legacy, bitmap in data.values())

    return dict(output_root=str(root), applied=apply, rollback=rollback, datasets=len(before),
                files_before=files(before), files_after=files(expected),
                changes=[str(p.relative_to(root)) for p in changes])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--writers-stopped", action="store_true")
    parser.add_argument("--rollback", action="store_true")
    print(json.dumps(migrate(**vars(parser.parse_args()))))


if __name__ == "__main__":
    main()
