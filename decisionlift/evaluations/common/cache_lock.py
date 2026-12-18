"""Guard short SQLite operations shared by folds and supervised feature workers."""

from contextlib import nullcontext
from pathlib import Path

from decisionlift.core.utils import paths
from decisionlift.core.utils.locking import file_lock


def transaction_lock(path, *, write=False, timeout=3600):
    """Coordinate active stores across workers, including the first schema creation.

    On shared storage a read-only connection can meet another worker's rollback journal.
    Take a separate POSIX lock before opening SQLite and release it after close. Readers
    of archived stores can use the original read-only path without creating sidecars.
    Keep this lock separate from the per-recipe locks held during a fit.
    """
    if not paths.on_cluster():
        return nullcontext()
    path = Path(path).resolve()
    lock = path.with_name(f".{path.name}.transactions.lock")
    if not write and not lock.is_file():
        return nullcontext()
    return file_lock(lock, shared=not write, timeout=timeout)
