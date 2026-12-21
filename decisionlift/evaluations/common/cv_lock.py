"""One byte per CV stripe. An existing dataset directory still uses the old locks.

The new file occupies the exact path older programs must mkdir, so an old writer
cannot silently create a second lock namespace after the offline cutover.
"""

import errno
import os
import stat
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from decisionlift.core.utils.locking import file_lock

SLOTS = 256
HEADER = b"decisionlift.cv-locks.v1\n"
# A bitmap of former slot names lets an offline rollback recreate the old tree.
EMPTY = b"0" * SLOTS
_guard = threading.Lock()
_active = {}


def _after_fork():
    # POSIX locks are not inherited. Drop inherited descriptors before the child
    # takes any locks of its own, so a later close cannot disrupt those locks.
    for handle, _ in _active.values():
        handle.close()
    _active.clear()
    _guard.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_guard.acquire, after_in_parent=_guard.release, after_in_child=_after_fork)


def _open(path, *, create):
    try:
        info = path.lstat()
    except FileNotFoundError:
        if not create:
            raise
        try:
            with path.open("xb") as new:
                new.write(HEADER + EMPTY)
        except FileExistsError:
            pass  # Another process reserved the path.
        info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"Expected an unlinked, ordinary CV lock file at {path}")
    handle = path.open("r+b", buffering=0)
    try:
        # A concurrent exclusive create may be finishing its single header write.
        end = time.monotonic() + 2
        while not os.fstat(handle.fileno()).st_size and time.monotonic() < end:
            time.sleep(0.01)
        opened = os.fstat(handle.fileno())
        if (not os.path.samestat(info, opened) or opened.st_size != len(HEADER) + SLOTS
                or handle.read(len(HEADER)) != HEADER):
            raise ValueError(f"Unrecognized or unfinished CV lock file at {path}")
        return handle
    except BaseException:
        handle.close()
        raise


def _region(handle, start, size, *, unlock=False):
    """Non-blocking POSIX record locks on GPFS. Windows needs a seek under the same mutex."""
    if os.name == "nt":
        import msvcrt

        handle.seek(start)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK if unlock else msvcrt.LK_NBLCK, size)
    else:
        import fcntl

        mode = fcntl.LOCK_UN if unlock else fcntl.LOCK_EX | fcntl.LOCK_NB
        fcntl.lockf(handle.fileno(), mode, size, start)


@contextmanager
def locked_ranges(path, slot=None, *, timeout=0):
    """Reserve one slot, or all slots of an existing file for offline maintenance.

    All local holders use one descriptor. Closing *any* other descriptor for
    that inode would cancel the process's POSIX locks, even on unrelated bytes.
    """
    path = Path(path)
    key = path.parent.resolve() / path.name
    if slot is not None and (type(slot) is not int or not 0 <= slot < SLOTS):
        raise ValueError("Invalid CV slot")
    start = len(HEADER) + (slot or 0)
    size = SLOTS if slot is None else 1
    owner, pid = threading.get_ident(), os.getpid()
    deadline = time.monotonic() + timeout
    while True:
        with _guard:
            entry = _active.get(key)
            if entry is None:
                entry = (_open(path, create=slot is not None), {})
            handle, held = entry
            if not held or (slot is not None and None not in held and slot not in held):
                try:
                    _region(handle, start, size)
                except BaseException as exc:
                    if not held:
                        handle.close()
                    if not isinstance(exc, OSError) or exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                        raise
                else:
                    held[slot] = owner
                    _active[key] = entry
                    break
            elif owner in (held.get(slot), held.get(None)):
                raise TimeoutError(f"Recursive CV lock at {path}, slot {slot}")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Timed out waiting for {path}, slot {slot}")
        time.sleep(min(0.1, remaining))
    try:
        if not os.path.samestat(path.lstat(), os.fstat(handle.fileno())):
            raise RuntimeError(f"CV lock path changed during acquisition: {path}")
        yield handle
    finally:
        if os.getpid() == pid:
            with _guard:
                try:
                    _region(handle, start, size, unlock=True)
                finally:
                    del held[slot]
                    if not held:
                        del _active[key]
                        handle.close()


@contextmanager
def cv_lock(path, slot, *, timeout=86400):
    path = Path(path)
    if type(slot) is not int or not 0 <= slot < SLOTS:
        raise ValueError("Invalid CV slot")
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.cutover.pending")
    if pending.exists() or path.is_symlink() or path.is_junction():
        raise ValueError(f"Linked or unfinished CV lock namespace at {path}")
    legacy = path.lstat() if path.is_dir() else None
    if legacy is not None:
        # Legacy workspaces stay compatible with their frozen workers.
        lock = file_lock(path / f"{slot:04d}.lock", timeout=timeout)
    else:
        lock = locked_ranges(path, slot, timeout=timeout)
    with lock:
        if pending.exists():
            raise RuntimeError(f"CV lock cutover in progress at {path}")
        if legacy is not None:
            current = path.lstat()
            if not stat.S_ISDIR(current.st_mode) or not os.path.samestat(legacy, current):
                raise RuntimeError(f"Legacy CV lock directory changed during acquisition: {path}")
        yield
