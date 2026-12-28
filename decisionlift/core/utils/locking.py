"""Cross-process file locks, automatically released by the OS after a crash."""

import errno
import hashlib
import os
import threading
import time
import weakref
from contextlib import contextmanager, nullcontext
from pathlib import Path

_mutex_guard = threading.Lock()
_mutexes = weakref.WeakValueDictionary()


def recover_rollback(path: Path) -> None:
    """Let SQLite roll back a hot journal under the caller's exclusive writer lease.

    Never open a missing database in create mode or remove a sidecar by hand.
    This is for rollback-mode writers only. A read-only audit must not call it.
    """
    journal = path.with_name(path.name + "-journal")
    if journal.is_symlink() or path.is_symlink():
        raise ValueError("A rollback journal and its database must not be links")
    if journal.is_file() and journal.stat().st_size:
        import sqlite3
        from contextlib import closing

        with closing(sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=rw", uri=True)) as db:
            db.execute("SELECT name FROM sqlite_master LIMIT 1").fetchone()


def publication_lock(directory: Path, relative: Path | str):
    """Bound new, independent file publications to sixteen locks per directory.

    Honor pre-existing lock names during upgrades. The pool uses relative names
    so distinct mount points choose the same lock. Switch writer versions only
    when idle. Never nest locks from the same pool or use them for leases.
    """
    name = Path(relative)
    previous = directory / name
    if previous.exists():
        return file_lock(previous)
    bucket = hashlib.sha256(name.as_posix().casefold().encode()).hexdigest()[0]
    return file_lock(directory / f"pool-{bucket}.lock")


def transaction_lock(path, *, write=False, timeout=3600):
    """Fence SQLite open through close against rollback journals on shared storage.

    The first writer creates the lock. Opening an archived store read-only must
    never create sidecars. Keep the transaction separate from long model fits.
    """
    from decisionlift.core.utils import paths

    if not paths.on_cluster():
        return nullcontext()
    path = Path(path).resolve()
    lock = path.with_name(f".{path.name}.transactions.lock")
    if not write and not lock.is_file():
        return nullcontext()
    return file_lock(lock, shared=not write, timeout=timeout)


def _thread_mutex(path):
    # POSIX record locks belong to a process. Serialize threads *before* opening
    # the lockfile: closing a second descriptor would release its process's lock.
    key = os.path.normcase(str(path.resolve()))
    with _mutex_guard:
        mutex = _mutexes.get(key)
        if mutex is None:
            mutex = threading.Lock()
            _mutexes[key] = mutex
        return mutex


def _after_fork():
    global _mutex_guard, _mutexes
    _mutex_guard = threading.Lock()
    _mutexes = weakref.WeakValueDictionary()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


@contextmanager
def file_lock(path: Path, *, timeout: float = 600, shared: bool = False):
    """POSIX record locks across nodes; Windows retains exclusive byte locks.

    BSD flock was observed to be node-local on the Mindwell GPFS mount. lockf
    requests POSIX record locks instead, still subject to the real two-node gate.
    Shared leases can overlap across processes; within one process we serialize.
    Never unlink a lockfile, and never mix old flock writers with this implementation.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mutex = _thread_mutex(path)
    started = time.monotonic()
    if not mutex.acquire(timeout=max(0, timeout)):
        raise TimeoutError(f"Timed out waiting for {path}")
    try:
        with _locked_handle(path, shared, timeout, started):
            yield
    finally:
        mutex.release()


@contextmanager
def _locked_handle(path, shared, timeout, started):
    with path.open("a+b") as handle:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"0")
            handle.flush()
        if os.name == "nt":
            import msvcrt

            def acquire():
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

            def release():
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.lockf(
                    handle.fileno(),
                    (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB,
                    0,
                    0,
                )

            def release():
                fcntl.lockf(handle.fileno(), fcntl.LOCK_UN, 0, 0)

        while True:
            try:
                acquire()
                break
            except OSError as exc:
                if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                    raise
                if time.monotonic() - started >= timeout:
                    raise TimeoutError(f"Timed out waiting for {path}") from exc
                time.sleep(0.1)
        try:
            yield
        finally:
            release()
