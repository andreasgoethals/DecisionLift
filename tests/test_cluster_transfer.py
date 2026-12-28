"""Two-tier export/local import, corruption rejection and repeated downloads."""

import json
import zipfile

import pytest

from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import file_sha256
from decisionlift.platform.vsc.transfer import export_bundle, import_bundle
from tests.test_cache_merge import cache, request, response


def test_prediction_import_never_hides_a_conflict_as_a_versioned_file(tmp_path):
    from decisionlift.evaluations.common.seal_predictions import stage
    from decisionlift.platform.vsc.transfer import _publish_file
    from tests.test_lossless_storage import _study

    source, sealed, originals = _study(tmp_path)
    stage(source, sealed, "B5", "toy")
    fresh = tmp_path / "import/results"
    private = fresh / "evaluation/toy.sqlite3"
    name = "predictions/B5/@toy.folds.sqlite3"
    with pytest.raises(ValueError, match="Missing private"):
        _publish_file(sealed / name, fresh / name)
    from decisionlift.evaluations.common import predictions

    incomplete = tmp_path / "incomplete/results"
    with predictions.connect(incomplete / "evaluation/toy.sqlite3"):
        pass
    with pytest.raises(ValueError, match="Missing private evaluation record"):
        _publish_file(sealed / name, incomplete / name)
    assert not (incomplete / name).exists()
    _publish_file(sealed / "evaluation/toy.sqlite3", private)
    assert _publish_file(sealed / name, fresh / name)[0] == "added"
    assert _publish_file(sealed / name, fresh / name)[0] == "reused"
    from decisionlift.platform.vsc.transfer import snapshot

    backup = snapshot(sealed / name, tmp_path / "backup.sqlite3")
    assert _publish_file(backup, fresh / name)[0] == "reused"
    with pytest.raises(ValueError, match="Conflicting prediction"):
        _publish_file(private, fresh / name)
    packed = next(iter(originals)).parents[2].relative_to(sealed) / "predictions.sqlite3"
    with pytest.raises(ValueError, match="Conflicting local prediction"):
        _publish_file(source / packed, fresh / packed)
    with pytest.raises(ValueError, match="Conflicting local prediction"):
        _publish_file(sealed / name, source / name)
    assert not list(fresh.rglob("*__vsc_*"))


def test_project_and_data_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("VSC_DATA", str(tmp_path / "DATA"))
    project = tmp_path / "PROJECT"
    project.mkdir()
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(project))
    remote = cache(paths.dataset_cache_path("fixture"), request("liquid"))
    log = paths.logs_dir("feature_creation") / "run.log"
    log.parent.mkdir(parents=True)
    log.write_text("finished")
    prediction = paths.results_dir("B1") / "predictions.parquet"
    prediction.parent.mkdir(parents=True)
    prediction.write_bytes(b"synthetic result")
    bundle = export_bundle()
    assert bundle.is_relative_to(project)
    assert file_sha256(remote.path)
    monkeypatch.delenv("VSC_DATA")
    monkeypatch.delenv("DECISIONLIFT_STAGING_ROOT")
    localroot = tmp_path / "LOCAL"
    monkeypatch.setattr(paths, "REPO_ROOT", localroot)
    local = cache(paths.dataset_cache_path("fixture"))
    local_log = paths.logs_dir("feature_creation") / "run.log"
    local_log.parent.mkdir(parents=True)
    local_log.write_text("local log must survive")
    report = import_bundle(bundle)
    assert report["caches"][0]["responses_added"] == 1
    assert local.get(request(), kind="verified_response") == response()
    assert local.get(request("liquid"), kind="verified_response") == response()
    assert local_log.read_text() == "local log must survive"
    assert len(list(local_log.parent.glob("run__vsc_*.log"))) == 1
    assert (
        paths.results_dir("B1") / prediction.name
    ).read_bytes() == prediction.read_bytes()
    again = import_bundle(bundle)
    assert again["caches"][0]["responses_added"] == 0
    assert all(item["status"] == "reused" for item in again["outputs"])


def test_compact_backup_omits_only_rebuildable_counts_and_keeps_responses(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    cache(paths.dataset_cache_path("fixture"), request("liquid"))
    counts = paths.token_audit_dir() / "liquid_counts.sqlite3"
    counts.parent.mkdir(parents=True)
    # Not opened as SQLite when explicitly omitted.
    counts.write_bytes(b"rebuildable token database")
    evidence = paths.manifests_dir("0") / "before_extraction/tokens_liquid.json"
    evidence.parent.mkdir(parents=True)
    evidence.write_text('{"status":"token evidence"}')
    with zipfile.ZipFile(export_bundle(include_token_counts=False)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    assert any(r["kind"] == "cache" for r in manifest["files"])
    assert any(r["path"].endswith("tokens_liquid.json") for r in manifest["files"])
    assert not any("token_audit/" in r["path"] for r in manifest["files"])
    assert "rebuildable merged token counts" in manifest["omitted"]


@pytest.mark.parametrize(
    "path,body,sha",
    [
        ("../outside.txt", b"x", "bad"),
        ("output_JEVPFN/3. experiment_0/logs/a.log", b"tampered", "bad"),
        ("output_JEVPFN/C:/secret", b"x", "bad"),
    ],
)
def test_bad_bundle_never_writes_research_files(tmp_path, monkeypatch, path, body, sha):
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    bundle = tmp_path / "bad.zip"
    record = {
        "path": path,
        "member": "files/file",
        "kind": "output",
        "sha256": sha,
        "bytes": len(body),
    }
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr(
            "manifest.json",
            json.dumps({"schema": "jevpfn.transfer.v1", "bundle_id": "test", "files": [record]}),
        )
        archive.writestr("files/file", body)
    with pytest.raises(ValueError):
        import_bundle(bundle)
    assert not paths.logs_dir("0").exists()


def test_import_not_allowed_on_vsc(isolated_output, tmp_path):
    with pytest.raises(RuntimeError, match="local"):
        import_bundle(tmp_path / "none.zip")


@pytest.mark.parametrize("local_is_frozen", [False, True])
def test_remote_freeze_is_history_and_cannot_activate_or_replace_local_freeze(
    tmp_path, monkeypatch, local_is_frozen
):
    import hashlib

    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    active = paths.manifests_dir("0") / "frozen_revision.json"
    if local_is_frozen:
        active.parent.mkdir(parents=True)
        active.write_text('local frozen stage', encoding="utf-8")
    body = b'{"git_head":"remote-stage","source_sha256":"remote-source"}'
    record = {
        "path": "output_JEVPFN/3. experiment_0/manifests/frozen_revision.json",
        "member": "files/frozen.json",
        "kind": "output",
        "sha256": hashlib.sha256(body).hexdigest(),
        "bytes": len(body),
    }
    bundle = tmp_path / "remote-freeze.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("files/frozen.json", body)
        archive.writestr("manifest.json", json.dumps({
            "schema": "jevpfn.transfer.v1", "bundle_id": "remote-freeze", "files": [record],
        }))
    imported = import_bundle(bundle)
    historical = active.parent / "imported_revisions" / (
        "frozen_revision__vsc_" + record["sha256"][:12] + ".json"
    )
    assert historical.read_bytes() == body
    assert imported["outputs"] == [{"status": "added", "path": str(historical)}]
    assert active.exists() is local_is_frozen
    if local_is_frozen:
        assert active.read_text(encoding="utf-8") == 'local frozen stage'
    repeated = import_bundle(bundle)
    assert repeated["outputs"] == [{"status": "reused", "path": str(historical)}]


def test_token_summary_rebases_and_retains_other_provider(tmp_path, monkeypatch):
    from decisionlift.core.utils.config import load_yaml
    from decisionlift.core.utils.serialization import write_json
    from decisionlift.platform.vsc.transfer import _combine_token_reports

    catalog = load_yaml("extractors")
    monkeypatch.setattr("decisionlift.platform.vsc.transfer.load_yaml", lambda _: catalog)
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    local, incoming = tmp_path / "local.json", tmp_path / "incoming.json"
    record = {"provider": "liquid", "audit_id": "fixed", "counts_database": "/remote/file.sqlite3"}
    write_json(local, {"self_hosted": [record], "hosted_unverified": {}})
    write_json(
        incoming,
        {
            "self_hosted": [{**record, "provider": "intern", "audit_id": "new"}],
            "hosted_unverified": {},
        },
    )
    _combine_token_reports(incoming, local)
    combined = json.loads(local.read_text())
    assert {r["provider"] for r in combined["self_hosted"]} == {"liquid", "intern"}
    assert all(str(tmp_path) in r["counts_database"] for r in combined["self_hosted"])


def test_interrupted_import_resumes_completed_datasets(tmp_path, monkeypatch):
    from decisionlift.features.stores.cache import ResponseCache
    from decisionlift.platform.vsc import transfer

    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path / "remote")
    cache(paths.dataset_cache_path("fixture"))
    other = ResponseCache(paths.dataset_cache_path("second"), "second")
    other.put(request(dataset="second"), response(), kind="verified_response")
    bundle = export_bundle()
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path / "local")
    real_merge = transfer.merge_cache
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated interruption")
        return real_merge(*args, **kwargs)

    monkeypatch.setattr(transfer, "merge_cache", interrupted)
    with pytest.raises(RuntimeError, match="interruption"):
        import_bundle(bundle)
    assert paths.dataset_cache_path("fixture").exists()
    monkeypatch.setattr(transfer, "merge_cache", real_merge)
    report = import_bundle(bundle)
    assert [r["responses_added"] for r in report["caches"]] == [0, 1]


def test_legacy_archived_receipt_imports_to_sibling_archive(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    bundle = tmp_path / "archive.zip"
    payload = b"reviewed historical receipt"
    record = dict(path="output_JEVPFN/03_exp0b/manifests/reports.json", member="files/old.json",
                  kind="output", sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload))
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr(record["member"], payload)
        archive.writestr("manifest.json", json.dumps(dict(
            schema="jevpfn.transfer.v1", bundle_id="archive-test", files=[record])))
    import_bundle(bundle)
    assert (paths.outputs_dir().parent / "archive/layout_20261126/03_exp0b/manifests/reports.json").read_bytes() == payload


def test_import_bounds_scratch_and_checks_the_last_member_before_publishing(tmp_path, monkeypatch):
    from pathlib import Path

    from decisionlift.platform.vsc import transfer

    external = tmp_path / "work"
    monkeypatch.setenv("DECISIONLIFT_RELEASE_STAGING", str(external))
    remote = tmp_path / "remote"
    remote.mkdir()
    monkeypatch.setenv("VSC_DATA", str(tmp_path / "remote-data"))
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(remote))
    output = paths.logs_dir("feature_creation")
    output.mkdir(parents=True)
    total = 31
    for i in range(total):
        (output / f"result-{i}.log").write_bytes(bytes([i]) * 32768)
    bundle = export_bundle()
    monkeypatch.delenv("VSC_DATA")
    monkeypatch.delenv("DECISIONLIFT_STAGING_ROOT")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path / "local")
    with zipfile.ZipFile(bundle) as incoming, zipfile.ZipFile(tmp_path / "bad.zip", "w") as bad:
        manifest = json.loads(incoming.read("manifest.json"))
        for r in manifest["files"]:
            bad.writestr(r["member"], incoming.read(r["member"]))
        manifest["files"][-1]["sha256"] = "0" * 64
        bad.writestr("manifest.json", json.dumps(manifest))
    with pytest.raises(ValueError, match="checksum mismatch"):
        import_bundle(tmp_path / "bad.zip")
    assert not paths.logs_dir("feature_creation").exists()

    observed = []
    real = transfer._install_staged

    def counted(temporary, destination, sha):
        staged = [p for p in external.rglob("*") if p.is_file()]
        assert staged == [temporary]
        observed.append(temporary.stat().st_size)
        return real(temporary, destination, sha)

    monkeypatch.setattr(transfer, "_install_staged", counted)
    report = import_bundle(bundle)
    assert report["bundle_sha256"] == file_sha256(bundle)
    assert observed == [32768] * total and not list(external.iterdir())
    for item in report["outputs"]:
        path = Path(item["path"])
        assert file_sha256(path) == file_sha256(output / path.name)
    assert {item["status"] for item in import_bundle(bundle)["outputs"]} == {"reused"}
    assert len(observed) == total
