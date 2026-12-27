"""Lockstep checks for expanded and immutable per-component feature releases."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import pandas as pd
import pytest

from decisionlift.core.utils.serialization import digest
from decisionlift.results import artifacts, response_packs, response_release


@pytest.fixture
def blocks(tmp_path):
    root, packed = tmp_path / "source", tmp_path / "destination"
    index = tmp_path / "response-index.json"
    rows = []
    for view in ("joint", "per_column"):
        folder = f"model/rows/{view}__{'a' * 16}"
        at = root / folder
        at.mkdir(parents=True)
        for name, frame in [
            ("features", pd.DataFrame({"row_id": ["r", "s"], "p": [0.35, float("nan")]})),
            ("requests", pd.DataFrame({"row_id": ["r"], "request_key": ["key"]})),
        ]:
            frame.to_parquet(at / f"{name}.parquet", index=False)
        sha = {p.name: artifacts.sha256_file(p) for p in at.glob("*.parquet")}
        meta = dict(
            schema="decisionlift.responses/1",
            suite="toy",
            data_identity="d",
            dataset="rows",
            component="model",
            representation=view,
            revision="v1",
            feature_columns=["p"],
            row_count=2,
            artifact_id="a" * 64,
            sha256=sha,
        )
        (at / "identity.json").write_text(json.dumps(meta))
        artifacts.write_manifest(at)
        rows.append(
            dict(
                component="model",
                dataset="rows",
                representation=view,
                artifact_id=meta["artifact_id"],
                features_sha256=sha["features.parquet"],
                requests_sha256=sha["requests.parquet"],
                rows=2,
                folder=folder,
                identity_sha256=digest(meta),
                revision="v1",
            )
        )
    index.write_text(
        json.dumps(
            dict(
                schema="decisionlift.response-index/1",
                suite="toy",
                models=1,
                datasets=1,
                artifacts=rows,
            )
        )
    )
    return index, root, packed


def test_new_participant_archives_publish_index_last(blocks, tmp_path, monkeypatch):
    from decisionlift.core.utils import files

    index, root, packed = blocks
    final = tmp_path / "installed.json"
    real = files.atomic_text

    def interrupt(path, payload):
        if path == final:
            assert (packed / "model.zip").is_file()
            raise OSError("index unavailable")
        real(path, payload)

    with monkeypatch.context() as patch:
        patch.setattr(files, "atomic_text", interrupt)
        with pytest.raises(OSError, match="index unavailable"):
            response_packs.install_new(index, root, packed, {"model"}, publish_index=final)
    assert not final.exists() and not (packed / "model.zip").exists()
    response_packs.install_new(index, root, packed, {"model"}, publish_index=final)
    assert response_release.verify_response_release(final, packed) == 2
    assert [f.name for f in packed.iterdir()] == ["model.zip"]


def _read(index, root):
    return response_release.load_features(
        index, root, component="model", dataset="rows", representation="joint", row_ids=["s", "r"]
    )


def test_packed_bundle_verification_allows_only_indexed_models(blocks, tmp_path):
    from decisionlift.results.fetch import bundle_problems

    index, root, _ = blocks
    bundle = tmp_path / "toy"
    summaries = bundle / "summaries"
    summaries.mkdir(parents=True)
    (summaries / "sources.json").write_text(json.dumps({"record_sha256": {}}))
    artifacts.write_manifest(summaries)
    packed = bundle / "artifacts/responses"
    response_packs.publish(index, root, packed, "model")
    (bundle / index.name).write_bytes(index.read_bytes())
    assert bundle_problems(bundle, artifacts=False, responses=True) == []
    from decisionlift.results.fetch import install

    destination = tmp_path / "consumer"
    count = install(bundle, "toy", destination)
    assert count > 0 and install(bundle, "toy", destination) == count
    assert (destination / "toy/artifacts/responses/model.zip").read_bytes() == (packed / "model.zip").read_bytes()
    (packed / "unreferenced.zip").touch()
    problems = bundle_problems(bundle, artifacts=False, responses=True)
    assert any("unreferenced.zip" in reason for reason in problems)


def test_stable_roundtrip_and_readers(blocks):
    index, root, packed = blocks
    target = response_packs.publish(index, root, packed, "model")
    expected = _read(index, root)
    before = target.stat().st_mtime_ns
    assert response_packs.publish(index, root, packed, "model") == target
    assert before == target.stat().st_mtime_ns
    other = response_packs.publish(index, root, root.parent / "other", "model")
    assert artifacts.sha256_file(other) == artifacts.sha256_file(target)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for actual in pool.map(lambda _: _read(index, packed), range(2)):
            pd.testing.assert_frame_equal(actual, expected, check_exact=True)
            assert actual.attrs == expected.attrs
    status = response_release.inventory(index, packed, "toy", verify=True)
    assert len(status) == 2 and all(r["local_status"] == "verified" for r in status)


def test_failed_staging_is_invisible_and_retryable(blocks, monkeypatch):
    index, root, packed = blocks

    def stop(*args, **kwargs):
        raise OSError("interrupted")

    with monkeypatch.context() as m:
        m.setattr(response_packs.shutil, "copyfileobj", stop)
        with pytest.raises(OSError, match="interrupted"):
            response_packs.publish(index, root, packed, "model")
    assert not (packed / "model.zip").exists()
    assert response_packs.publish(index, root, packed, "model").exists()


def test_refuse_ambiguous_and_unknown_files(blocks):
    index, root, packed = blocks
    with pytest.raises(ValueError, match="separate"):
        response_packs.publish(index, root, root / "inside", "model")
    target = response_packs.publish(index, root, packed, "model")
    folder = packed / json.loads(index.read_bytes())["artifacts"][0]["folder"]
    folder.mkdir(parents=True)
    with pytest.raises(ValueError, match="Ambiguous"):
        _read(index, packed)
    folder.rmdir()
    with ZipFile(target, "a") as z:
        z.writestr("../unexpected", "reject")
    with pytest.raises(ValueError, match="inventory"):
        _read(index, packed)
    with pytest.raises(ValueError, match="inventory"):
        response_packs.publish(index, root, packed, "model")


def test_selective_fetch_retries_without_shadowing_a_pack(blocks, tmp_path):
    import shutil

    from decisionlift.results import fetch

    index, root, _ = blocks
    installed = tmp_path / "installed"
    packed = installed / "toy" / "artifacts" / "responses"
    target = response_packs.publish(index, root, packed, "model")
    before = artifacts.sha256_file(target)
    bundle = tmp_path / "bundle"
    key = json.loads(index.read_bytes())["artifacts"][0]["folder"]
    folder = bundle / "artifacts" / "responses" / key
    shutil.copytree(root / key, folder)
    shutil.copyfile(index, bundle / "response-index.json")
    assert fetch.install(bundle, "toy", installed) == 5
    assert fetch.install(bundle, "toy", installed) == 5
    assert not (packed / key).exists()
    (folder / "identity.json").write_text("different")
    with pytest.raises(ValueError, match="different feature release"):
        fetch.install(bundle, "toy", installed, force=True)
    assert artifacts.sha256_file(target) == before
    assert not (packed / key).exists()
    pd.testing.assert_frame_equal(_read(index, packed), _read(index, root), check_exact=True)


def test_publication_cannot_hide_existing_blocks(blocks):
    import shutil

    index, root, packed = blocks
    shutil.copytree(root, packed)
    with pytest.raises(ValueError, match="Expanded"):
        response_packs.publish(index, root, packed, "model")
    assert not (packed / "model.zip").exists()
    pd.testing.assert_frame_equal(_read(index, packed), _read(index, root))


def test_retry_with_interrupted_feature_install(blocks, tmp_path, monkeypatch):
    import shutil

    from decisionlift.core.utils import files
    from decisionlift.results import fetch

    index, root, _ = blocks
    installed = tmp_path / "installed"
    bundle = tmp_path / "bundle"
    key = json.loads(index.read_bytes())["artifacts"][0]["folder"]
    folder = installed / "toy" / "artifacts" / "responses" / key
    shutil.copytree(root / key, bundle / "artifacts" / "responses" / key)
    shutil.copyfile(index, bundle / index.name)
    replace = files.atomic_replace

    def stop(source, dest):
        if dest.name == "features.parquet":
            assert not source.is_relative_to(folder)
            raise files.ReplacementBlocked("blocked")
        replace(source, dest)

    with monkeypatch.context() as m:
        m.setattr(files, "atomic_replace", stop)
        with pytest.raises(files.ReplacementBlocked):
            fetch.install(bundle, "toy", installed)
    assert not folder.exists()
    assert fetch.install(bundle, "toy", installed, members=[bundle / index.name]) == 1
    assert fetch.install(bundle, "toy", installed) == 5
    _read(installed / "toy" / index.name, folder.parents[2])
    (folder / ".stray.pending").touch()
    with pytest.raises(ValueError, match="stray.pending"):
        fetch.install(bundle, "toy", installed)


@pytest.mark.parametrize("expanded", [False, True])
def test_forced_index_change_cannot_orphan_installed_archive(blocks, tmp_path, expanded):
    import shutil

    from decisionlift.results import fetch

    index, root, _ = blocks
    installed = tmp_path / "installed"
    packed = installed / "toy" / "artifacts" / "responses"
    if expanded:
        shutil.copytree(root, packed)
    else:
        response_packs.publish(index, root, packed, "model")
    original = installed / "toy" / index.name
    original.write_bytes(index.read_bytes())
    doc = json.loads(index.read_bytes())
    doc["artifacts"][0]["features_sha256"] = "0" * 64
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / index.name).write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="checksum"):
        fetch.install(bundle, "toy", installed, force=True)
    assert original.read_bytes() == index.read_bytes()
    _read(original, packed)


@pytest.mark.parametrize("difference", ["version", "artifact", "dataset"])
def test_publish_respects_an_already_installed_release(blocks, tmp_path, difference):
    index, root, _ = blocks
    document = json.loads(index.read_text())
    document.update(suite_version="1", dataset_sha256={"rows": "a" * 64})
    # This fixture has no row binding. Remove it again for the successful staging check.
    index.write_text(json.dumps(document))
    target = tmp_path / "records" / "toy"
    target.mkdir(parents=True)
    packed = target / "artifacts" / "responses"
    if difference == "version":
        document["suite_version"] = "2"
    elif difference == "artifact":
        document["artifacts"][0]["revision"] = "other"
    else:
        document["dataset_sha256"]["rows"] = "b" * 64
    installed = target / "response-index.json"
    installed.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="Installed release"):
        response_packs.publish(index, root, packed, "model")
    assert not (packed / "model.zip").exists()
    fresh = json.loads(index.read_text())
    fresh.pop("dataset_sha256")
    for path in (installed, index):
        path.write_text(json.dumps(fresh))
    assert response_packs.publish(index, root, packed, "model").is_file()


def test_block_streams_are_identical_without_extraction(blocks, monkeypatch):
    from decisionlift.results import resources

    index, root, packed = blocks
    doc = json.loads(index.read_bytes())
    response_packs.publish(index, root, packed, "model")

    def unexpected(*args, **kwargs):
        pytest.fail("Streaming a block should not extract it to a temporary directory")

    monkeypatch.setattr(response_packs.tempfile, "TemporaryDirectory", unexpected)
    assert response_release.verify_response_release(index, packed) == 2
    assert {r["local_status"] for r in response_release.inventory(index, packed, "toy", verify=True)} == {"verified"}
    pd.testing.assert_frame_equal(_read(index, root), _read(index, packed))
    for row in doc["artifacts"]:
        def payloads(folder, row=row):
            return [(name, size, stream.read())
                    for name, size, stream in response_packs.block_files(folder, row, doc, resources.FILES)]

        streamed = payloads(packed)
        assert streamed == payloads(root)
        assert tuple(name for name, _, _ in streamed) == resources.FILES
        assert all(size == len(data) for _, size, data in streamed)


def test_rollback_attempts_every_pack_even_after_a_sharing_violation(tmp_path, monkeypatch):
    from decisionlift.core.utils import files

    index, destination = tmp_path / "source.json", tmp_path / "installed"
    index.write_text("{}")

    recovery = []

    def pack(index, directory, staged, component):
        staged.mkdir(exist_ok=True)
        path = staged / f"{component}.zip"
        path.write_bytes(b"fixture")
        recovery.append(path)
        return path

    def stop(source, dest):
        if source == destination / "two.zip":
            raise PermissionError("locked")
        source.replace(dest)

    def fail_index(*args):
        raise OSError("index unavailable")

    monkeypatch.setattr(response_packs, "publish", pack)
    monkeypatch.setattr(files, "atomic_text", fail_index)
    monkeypatch.setattr(files, "atomic_replace", stop)
    with pytest.raises(files.ReplacementBlocked):
        response_packs.install_new(index, tmp_path, destination, {"one", "two"}, publish_index=index)
    assert (destination / "two.zip").is_file()
    assert not (destination / "one.zip").exists()
    assert recovery[0].name == "one.zip"
    assert recovery[0].read_bytes() == b"fixture"
