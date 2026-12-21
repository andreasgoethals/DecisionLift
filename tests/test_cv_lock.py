"""Concurrency, compatibility, scope and offline retirement of CV lock inodes."""

import errno
import os
import subprocess
import sys
import threading
from contextlib import contextmanager

import pytest

from decisionlift.core.utils.locking import file_lock
from decisionlift.evaluations.common import cv_lock as locks
from decisionlift.platform.vsc import cv_lock_migration as migration

DATASET = "BIN_TEXT_FAKE_JOB_POSTING"
OTHER = "REG_TEXT_BOOK_READABILITY"


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "DecisionLift" / "output"
    root.mkdir(parents=True)
    return root


def _namespace(root):
    return root / "B/B1/results/cv_locks" / DATASET


def _legacy(path, *slots):
    path.mkdir(parents=True)
    for slot in slots:
        (path / f"{slot:04d}.lock").write_bytes(b"0")


def _probe(path, *slots):
    code = """
import sys
from decisionlift.evaluations.common.cv_lock import cv_lock
for slot in sys.argv[2:]:
    try:
        with cv_lock(sys.argv[1], int(slot), timeout=0):
            print('free')
    except TimeoutError:
        print('held')
"""
    proc = subprocess.run([sys.executable, "-B", "-c", code, str(path), *map(str, slots)],
                          text=True, capture_output=True, check=True, timeout=30)
    return proc.stdout.splitlines()


def test_one_namespace_with_independent_bytes_and_legacy_fail_closed(root):
    path = _namespace(root)
    with locks.cv_lock(path, 0):
        with locks.cv_lock(path, 255):
            assert _probe(path, 0, 1, 255) == ["held", "free", "held"]
            with pytest.raises(TimeoutError), locks.cv_lock(path, 0):
                pytest.fail("A nested worker reentered the same slot")
        # A second descriptor close would have released slot 0 on POSIX.
        assert _probe(path, 0, 255) == ["held", "free"]
        with pytest.raises(FileExistsError), file_lock(path / "0000.lock", timeout=0):
            pytest.fail("Frozen worker bypassed the range lock")
    assert _probe(path, 0, 255) == ["free", "free"]
    assert list(path.parent.iterdir()) == [path]
    assert not locks._active


def test_local_threads_exclude_same_slot_and_keep_other_worker_locked(root):
    path = _namespace(root)
    seen = []

    def worker():
        with locks.cv_lock(path, 11, timeout=0):
            seen.append("different")
            try:
                with locks.cv_lock(path, 10, timeout=0.01):
                    seen.append("unguarded")
            except TimeoutError:
                seen.append("blocked")

    with locks.cv_lock(path, 10):
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join(5)
        assert not thread.is_alive() and seen == ["different", "blocked"]
        with pytest.raises(TimeoutError):
            migration.migrate(root, rollback=True)
        assert _probe(path, 10, 11) == ["held", "free"]
    assert not locks._active


def test_crash_releases_range_and_bad_slots_are_refused(root):
    path = _namespace(root)
    for slot in (True, -1, 256, 1.5, None):
        with pytest.raises(ValueError), locks.cv_lock(path, slot):
            pytest.fail("Invalid slot")
    code = """
import os, sys
from decisionlift.evaluations.common.cv_lock import cv_lock
with cv_lock(sys.argv[1], 42):
    os._exit(15)
"""
    proc = subprocess.run([sys.executable, "-B", "-c", code, str(path)], timeout=30)
    assert proc.returncode == 15
    with locks.cv_lock(path, 42, timeout=0):
        pass


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX descriptor inheritance")
def test_fork_drops_inherited_descriptors_without_releasing_parent(root):
    path = _namespace(root)
    with locks.cv_lock(path, 8):
        pid = os.fork()
        if pid == 0:
            try:
                if locks._active:
                    os._exit(2)
                with locks.cv_lock(path, 9, timeout=0):
                    try:
                        with locks.cv_lock(path, 8, timeout=0):
                            os._exit(3)
                    except TimeoutError:
                        os._exit(0)
            except BaseException:
                os._exit(4)
        assert os.waitpid(pid, 0) == (pid, 0)
        assert _probe(path, 8, 9) == ["held", "free"]


def test_real_io_error_is_not_treated_as_contention(root, monkeypatch):
    def broken(*args, **kwargs):
        raise OSError(errno.EIO, "disk error")

    monkeypatch.setattr(locks, "_region", broken)
    with pytest.raises(OSError, match="disk error"), locks.cv_lock(_namespace(root), 7):
        pytest.fail("Entered after lock error")
    assert not locks._active


def test_legacy_and_compact_migration_checks_all_locks_and_restores_exact_slots(root):
    path = _namespace(root)
    _legacy(path, 0, 11, 255)
    other = path.with_name(OTHER)
    _legacy(other, 28, 29)
    with file_lock(other / "0028.lock"):
        with pytest.raises(TimeoutError), locks.cv_lock(other, 28, timeout=0):
            pytest.fail("Legacy lock was ignored")
        with pytest.raises(TimeoutError):
            migration.migrate(root, apply=True, writers_stopped=True)
        assert path.is_dir()
        assert _probe(other, 28, 29) == ["held", "free"]
    with pytest.raises(ValueError, match="writers-stopped"):
        migration.migrate(root, apply=True)
    plan = migration.migrate(root)
    assert plan["files_before"] == 5 and plan["files_after"] == 2 and path.is_dir()
    migration.migrate(root, apply=True, writers_stopped=True)
    assert path.is_file() and other.is_file()
    assert migration.migrate(root)["changes"] == []
    with locks.cv_lock(path, 7), pytest.raises(TimeoutError):
        migration.migrate(root, rollback=True, apply=True, writers_stopped=True)
    assert path.is_file() and other.is_file()
    result = migration.migrate(root, rollback=True, apply=True, writers_stopped=True)
    assert result["files_before"] == 2 and result["files_after"] == 5
    assert {p.name: p.read_bytes() for p in path.iterdir()} == {
        "0000.lock": b"0", "0011.lock": b"0", "0255.lock": b"0"}
    assert {p.name for p in other.iterdir()} == {"0028.lock", "0029.lock"}
    assert migration.migrate(root, rollback=True)["changes"] == []


def test_legacy_waiter_rechecks_directory_after_acquisition(root, monkeypatch):
    path = _namespace(root)
    _legacy(path, 4)

    @contextmanager
    def stale_lock(*args, **kwargs):
        path.rename(path.with_name("detached"))
        _legacy(path, 4)
        yield

    monkeypatch.setattr(locks, "file_lock", stale_lock)
    with pytest.raises(RuntimeError, match="directory changed"), locks.cv_lock(path, 4):
        pytest.fail("A waiter entered under a detached lock")


def test_contract_fixtures_are_phase_scoped_and_flat_phase_zero_files_are_untouched(root):
    flat = root / "general/0/results/cv_locks"
    b0 = root / "B/B0/results/cv_locks"
    fixtures = [folder / f"EXP0_PREDICTOR_{kind}" for folder in (flat, b0)
                for kind in ("binary", "multiclass", "regression", "wide_multiclass",
                             "wide_multiclass_10", "wide_multiclass_tabstar")]
    for path in fixtures:
        _legacy(path, 0, 5)
    ignored = flat / "1865.lock"
    ignored.write_bytes(b"untouched")
    result = migration.migrate(root, apply=True, writers_stopped=True)
    assert result["files_before"] == 24 and result["files_after"] == 12
    assert all(path.is_file() for path in fixtures)
    migration.migrate(root, apply=True, writers_stopped=True, rollback=True)
    assert ignored.read_bytes() == b"untouched" and all(path.is_dir() for path in fixtures)
    for path in (flat / "EXP0_PREDICTOR_unknown", b0 / "1865.lock", flat / "0001.lock",
                 _namespace(root).with_name("EXP0_PREDICTOR_binary")):
        path.mkdir(parents=True)
        with pytest.raises(ValueError, match="Unrecognized"):
            migration.migrate(root)
        path.rmdir()


@pytest.mark.parametrize("name,content", [("0000.lock", b"X"), ("0256.lock", b"0"),
                                          ("UNKNOWN", b"0"), ("data.sqlite3", b"evidence")])
def test_abort_unknown_content_before_changing_any_dataset(root, name, content):
    path = _namespace(root)
    _legacy(path, 42)
    other = path.with_name(OTHER)
    _legacy(other)
    (other / name).write_bytes(content)
    with pytest.raises(ValueError):
        migration.migrate(root, apply=True, writers_stopped=True)
    assert path.is_dir() and (other / name).read_bytes() == content


def test_reject_unknown_directory_hard_link_and_interrupted_cutover(root):
    path = _namespace(root)
    _legacy(path, 3)
    extra = path.parent / "other"
    extra.mkdir()
    with pytest.raises(ValueError, match="Unrecognized"):
        migration.migrate(root)
    extra.rmdir()
    link = path / "0004.lock"
    link.hardlink_to(path / "0003.lock")
    with pytest.raises(ValueError):
        migration.migrate(root)
    link.unlink()
    path.with_name(f".{path.name}.cutover.pending").mkdir()
    with pytest.raises(ValueError), locks.cv_lock(path, 7):
        pytest.fail("Entered an unfinished switch")
    with pytest.raises(ValueError):
        migration.migrate(root)


@pytest.mark.parametrize("legacy", [True, False])
def test_offline_migration_detects_another_process(root, legacy):
    path = _namespace(root)
    if legacy:
        _legacy(path, 12)
    code = """
import sys
from decisionlift.evaluations.common.cv_lock import cv_lock
with cv_lock(sys.argv[1], 12, timeout=0):
    print("ready", flush=True)
    sys.stdin.readline()
"""
    with subprocess.Popen([sys.executable, "-B", "-c", code, str(path)], text=True,
                          stdout=subprocess.PIPE, stdin=subprocess.PIPE) as worker:
        try:
            assert worker.stdout.readline().strip() == "ready"
            with pytest.raises(TimeoutError):
                migration.migrate(root, apply=True, writers_stopped=True, rollback=not legacy)
            assert path.is_dir() == legacy
        finally:
            worker.communicate("\n", timeout=30)
    assert worker.returncode == 0


def test_symlink_cannot_redirect_maintenance(root):
    path = _namespace(root)
    _legacy(path, 12)
    link = path.with_name(OTHER)
    try:
        link.symlink_to(path, target_is_directory=True)
    except OSError:
        pytest.skip("Creation of symbolic links unavailable")
    with pytest.raises(ValueError, match="Linked"):
        migration.migrate(root, apply=True, writers_stopped=True)
    assert (path / "0012.lock").read_bytes() == b"0"


def test_explicit_idle_scheduler_check_and_exact_root(root, monkeypatch):
    path = _namespace(root)
    _legacy(path, 0, 1)
    with pytest.raises(ValueError, match="exactly"):
        migration.migrate(path, apply=True, writers_stopped=True)
    monkeypatch.setattr(migration.paths, "on_cluster", lambda: True)
    monkeypatch.setattr(migration.paths, "durable_project_override", lambda: root.parent.parent)

    def busy(*, allow_current):
        assert allow_current
        raise RuntimeError("Still queued")

    monkeypatch.setattr(migration, "require_idle_vsc", busy)
    with pytest.raises(RuntimeError, match="queued"):
        migration.migrate(root, apply=True, writers_stopped=True)
    assert path.is_dir()


def test_lock_files_are_neither_published_nor_cleaned(root):
    from decisionlift.platform.vsc import maintenance, scratch_capacity, scratch_stage, transfer

    path = _namespace(root)
    with locks.cv_lock(path, 8):
        assert maintenance.protected_output(path.relative_to(root))
        assert list(transfer._output_files(root, include_token_counts=True)) == []
        assert list(scratch_stage._regular_files(root)) == []
        assert scratch_capacity.retire_published_mutable(root.parent)["files"] == []
        assert path.is_file()


def test_cutover_retries_transient_windows_reader_and_never_replaces(root, monkeypatch):
    old, new = root / "proposed", root / "installed"
    old.mkdir()
    original = type(old).rename
    seen = []

    def interrupted(path, target):
        seen.append(path)
        if len(seen) == 1:
            exc = PermissionError("Temporary reader")
            exc.winerror = 5
            raise exc
        return original(path, target)

    monkeypatch.setattr(type(old), "rename", interrupted)
    migration._rename(old, new)
    assert seen == [old, old] and new.is_dir()
    old.mkdir()
    seen.clear()
    with pytest.raises(PermissionError):
        migration._rename(old, new)
    assert len(seen) == 1 and new.is_dir() and old.is_dir()

    # A second reader can replace the source or install the target during the delay.
    new.rmdir()
    for change in ("source", "target"):
        seen.clear()

        def during_retry(_delay, change=change):
            if change == "source":
                original(old, root / "detached")
                old.mkdir()
            else:
                new.mkdir()

        monkeypatch.setattr(migration.time, "sleep", during_retry)
        with pytest.raises(PermissionError, match="Temporary reader"):
            migration._rename(old, new)
        assert len(seen) == 1 and old.is_dir() and new.exists() == (change == "target")
