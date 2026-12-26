"""The active store, legacy migration and wire round trip share logical bytes."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from decisionlift.results import fetch, ownership, store
from decisionlift.results import score_batches as batches
from decisionlift.results.schema import DatasetRef, ScoreRecord
from tests.test_results_store import record


def sample(dataset):
    return record(dataset=DatasetRef(dataset, "1"))


def test_byte_identity_and_resumable_staging(tmp_path):
    source, dest = tmp_path / "source", tmp_path / "staged"
    originals = {}
    for dataset in ("a", "_all", "XX"):
        r = sample(dataset)
        raw = json.dumps(r.to_dict(), indent=3).encode() + b"\n\n"
        r.write(source).write_bytes(raw)
        originals[r.path(dest)] = raw
    suite = r.suite
    assert batches.migrate(suite, source, dest) == batches.migrate(suite, source, dest) == 3
    assert len(list(dest.rglob("*.json"))) == 1
    assert [p.stem for p in store.record_files(suite, dest)] == ["_all", "a", "XX"]
    assert dict(store.iter_record_bytes(suite, dest)) == originals
    assert [p for p, _ in store.iter_record_bytes(suite, dest)] == store.record_files(suite, dest)
    for path, data in originals.items():
        assert store.record_bytes(path) == data
        assert store.record_sha256(path) == hashlib.sha256(data).hexdigest()
    f = path.with_name(batches.NAME)
    assert len(json.loads(f.read_bytes())["records"]) == 3
    assert ownership.record_component("results/" + f.relative_to(dest).as_posix()) == "liquid"
    with pytest.raises(ValueError):
        batches.migrate(suite, source, source / "staged")
    sample("new").write(source)
    with pytest.raises(ValueError, match="Conflicting"):
        batches.migrate(suite, source, dest)


def test_component_lock_and_supersede_preserve_other_members(tmp_path):
    def write(i):
        return store.write_record(sample(f"d{i}"), tmp_path)[0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(write, range(9)))
    assert len(list(tmp_path.rglob("*.lock"))) == 1
    before = [store.record_bytes(p) for p in paths]
    newer = replace(sample("d0"), provenance=record(commit="e" * 40).provenance)
    assert store.write_record(newer, tmp_path, supersede=True)[1] == "superseded"
    assert store.superseded_path(sample("d0"), tmp_path).read_bytes() == before[0]
    assert [store.record_bytes(p) for p in paths[1:]] == before[1:]
    assert ScoreRecord.read(paths[0]) == newer
    with pytest.raises(ValueError, match="duplicate"):
        store.write_record(sample("D0"), tmp_path)


def test_mixed_and_damaged_layout_refused(tmp_path):
    path, _ = store.write_record(record(), tmp_path)
    batch = path.with_name(batches.NAME)
    path.write_bytes(store.record_bytes(path))
    with pytest.raises(ValueError, match="Mixed"):
        store.record_files(record().suite, tmp_path)
    path.unlink()
    batch.write_bytes(batch.read_bytes().replace(b"0.91", b"0.98"))
    with pytest.raises(ValueError, match="Damaged"):
        store.record_bytes(path)
    with pytest.raises(ValueError, match="Damaged"):
        store.write_record(sample("other"), tmp_path)
    batch.write_bytes(batch.read_bytes()[:-1])
    with pytest.raises(ValueError, match="length"):
        store.record_files(record().suite, tmp_path)


def test_install_merges_into_packed_component_and_preserves_wire_bytes(tmp_path):
    src, dest = tmp_path / "release", tmp_path / "target"
    suite = record().suite
    for name in ("early", "later"):
        r = sample(name)
        f = r.path(src).relative_to(src / suite)
        payload = src / "records" / f
        payload.parent.mkdir(exist_ok=True, parents=True)
        payload.write_bytes(json.dumps(r.to_dict(), indent=4).encode())
        assert fetch.install(src, suite, dest, members=[payload]) == 1
        assert store.record_bytes(r.path(dest)) == payload.read_bytes()
    assert len(store.record_files(suite, dest)) == 2
    assert len(list(dest.rglob("*.json"))) == 1
    payload.write_bytes(payload.read_bytes() + b"\n")
    with pytest.raises(SystemExit, match="force"):
        fetch.install(src, suite, dest)
    fetch.install(src, suite, dest, force=True)
    assert store.record_bytes(r.path(dest)) == payload.read_bytes()
    assert ScoreRecord.read(sample("early").path(dest)) == sample("early")


def test_casefold_aliases_rejected_before_taking_the_same_lock_twice(tmp_path):
    members = [tmp_path / "records" / "A1" / name / "one.json" for name in ("model", "MODEL")]
    with pytest.raises(ValueError, match="Case-colliding"):
        fetch.install(tmp_path, record().suite, tmp_path / "out", members=members)


def test_redirected_loose_record_cannot_be_migrated(tmp_path):
    r = sample("redirected")
    source = tmp_path / "source"
    target = r.write(tmp_path / "elsewhere")
    path = r.path(source)
    path.parent.mkdir(parents=True)
    try:
        path.symlink_to(target)
    except OSError:
        pytest.skip("This account cannot create symbolic links")
    with pytest.raises(ValueError, match="Redirected"):
        batches.migrate(r.suite, source, tmp_path / "stage")
    assert not (tmp_path / "stage").exists()


def test_safe_ancestor_alias_keeps_links_inside_results_forbidden(tmp_path):
    alias = tmp_path / "alias"
    physical = tmp_path / "physical"
    physical.mkdir()
    try:
        alias.symlink_to(physical, target_is_directory=True)
    except OSError:
        pytest.skip("This account cannot create symbolic links")
    root = alias / "results"
    r = sample("item")
    assert store.write_record(r, root)[1] == "written"
    assert ScoreRecord.read(r.path(physical / "results")) == r
    redirected = tmp_path / "other"
    redirected.mkdir()
    (redirected / r.suite).symlink_to(physical / "results" / r.suite, target_is_directory=True)
    with pytest.raises(ValueError, match="Redirected"):
        store.write_record(r, redirected)


def test_submission_checks_only_changed_logical_members(git_workspace, monkeypatch):
    import subprocess
    from pathlib import Path

    from decisionlift.results.verification import submitted_scores

    monkeypatch.chdir(git_workspace)

    def commit():
        subprocess.run(["git", "add", "results", ".gitattributes"], check=True)
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                        "-c", "commit.gpgsign=false", "commit", "-qm", "snapshot"], check=True)

    subprocess.run(["git", "init", "-q"], check=True)
    Path(".gitattributes").write_text("*.json -text\n")
    root = Path("results")
    first = sample("first").write(root)
    sample("second").write(root)
    commit()
    values = batches.members(first.parent)
    for path in batches.paths(first.parent):
        path.unlink()
    batches.publish(first.parent, values)
    commit()
    assert list(submitted_scores()) == []
    third, _ = store.write_record(sample("third"), root)
    commit()
    assert list(submitted_scores()) == [third]
    values = batches.members(first.parent)
    values["first"] += b"\n"
    batches.publish(first.parent, values)
    commit()
    assert list(submitted_scores()) == [first]
