"""Content-addressed evidence keys, bundle verification and evidence installation stay strict."""
import json
from types import SimpleNamespace

import pytest

from decisionlift.results import artifacts, migrate
from decisionlift.results.verification import checksum_problems


def _evidence(tmp_path, content=b"measurement"):
    source = tmp_path / "evidence.txt"
    source.write_bytes(content)
    (key, checksum), = artifacts.publish_evidence(source, root=tmp_path / "root", suite="toy").items()
    return source, key, checksum


def test_content_address_must_match_declared_checksum(tmp_path):
    _, key, checksum = _evidence(tmp_path)
    bundle = tmp_path / "root" / "toy"
    evidence = artifacts.evidence_dir("toy", tmp_path / "root")
    good = SimpleNamespace(provenance=SimpleNamespace(artifact_checksums={key: checksum}))
    assert checksum_problems(good, {}, required=True, evidence=evidence, bundle=bundle) == ([], 1)
    # The key names an absent address; the declared value names an installed file. The
    # fallback must not let the declared file stand in for the missing key.
    other = artifacts.evidence_key("f" * 64)
    bad = SimpleNamespace(provenance=SimpleNamespace(artifact_checksums={other: checksum}))
    problems, checked = checksum_problems(bad, {}, required=True, evidence=evidence, bundle=bundle)
    assert checked == 0 and len(problems) == 1 and "address" in problems[0]


def _bundle(tmp_path):
    from tests.test_results_layer import _bundle as build

    return build(tmp_path)[1] / "toy"


def test_bundle_rejects_declared_checksum_that_differs_from_key(tmp_path):
    from decisionlift.results import ScoreRecord, fetch

    bundle = _bundle(tmp_path)
    assert fetch.bundle_problems(bundle, artifacts=True) == []
    record, = (bundle / "records").rglob("*.json")
    data = json.loads(record.read_text(encoding="utf-8"))
    checksums = data["provenance"]["artifact_checksums"]
    (key, _), = checksums.items()
    checksums[key] = "e" * 64
    record.write_text(json.dumps(data), encoding="utf-8")
    ScoreRecord.read(record)
    sources = bundle / "summaries" / "sources.json"
    listed = json.loads(sources.read_text(encoding="utf-8"))
    listed["record_sha256"] = {k: artifacts.sha256_file(record) for k in listed["record_sha256"]}
    sources.write_text(json.dumps(listed), encoding="utf-8")
    artifacts.write_manifest(bundle / "summaries")
    problems = fetch.bundle_problems(bundle, artifacts=True)
    assert any("differs from its key" in p for p in problems)


@pytest.mark.parametrize("damage", ["missing", "corrupt", "record"])
def test_bundle_problems_reports_unreadable_files(tmp_path, damage):
    from decisionlift.results import fetch

    bundle = _bundle(tmp_path)
    sources = bundle / "summaries" / "sources.json"
    if damage == "missing":
        sources.unlink()
    elif damage == "corrupt":
        sources.write_text("{not json", encoding="utf-8")
    else:
        record, = (bundle / "records").rglob("*.json")
        record.write_text("{not json", encoding="utf-8")
        listed = json.loads(sources.read_text(encoding="utf-8"))
        listed["record_sha256"] = {k: artifacts.sha256_file(record) for k in listed["record_sha256"]}
        sources.write_text(json.dumps(listed), encoding="utf-8")
    artifacts.write_manifest(bundle / "summaries")
    problems = fetch.bundle_problems(bundle, artifacts=True)
    assert problems and all(isinstance(p, str) for p in problems)


def test_install_evidence_verifies_same_size_copy(tmp_path):
    source, _, checksum = _evidence(tmp_path)
    installed = artifacts.evidence_dir("toy", tmp_path / "root") / checksum
    installed.write_bytes(b"Measurement")  # same size, different content
    with pytest.raises(ValueError, match="corrupt"):
        migrate.install_evidence({checksum: source}, "toy", tmp_path / "root")
    installed.write_bytes(source.read_bytes())
    assert migrate.install_evidence({checksum: source}, "toy", tmp_path / "root") == 0


def test_restore_evidence_uses_content_and_preserves_records(tmp_path):
    from decisionlift.cli import main
    from decisionlift.results import store

    _bundle(tmp_path)
    root = tmp_path / "local"
    original = {f: store.record_bytes(f) for f in store.record_files("toy", root)}
    (target,) = artifacts.evidence_dir("toy", root).iterdir()
    data = target.read_bytes()
    target.unlink()
    src = tmp_path / "sources"
    src.mkdir()
    (src / target.name).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Unable to locate"):
        artifacts.restore_evidence("toy", root, [src])
    assert not target.exists()
    (src / "renamed").write_bytes(data)
    assert main(["--root", str(root), "restore-evidence", "--suite", "toy", "--from", str(src)]) == 0
    assert target.read_bytes() == data
    assert artifacts.restore_evidence("toy", root, [src]) == 0
    assert original == {f: store.record_bytes(f) for f in store.record_files("toy", root)}
    target.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="corrupt"):
        artifacts.restore_evidence("toy", root, [src])
    assert target.read_bytes() == b"wrong"


def test_recovery_rechecks_content_before_install(tmp_path):
    source = tmp_path / "receipt"
    source.write_bytes(b"changed")
    root = tmp_path / "bundle"
    with pytest.raises(ValueError, match="changed"):
        artifacts.publish_evidence(source, root=root, suite="toy", expected_sha256="b" * 64)
    assert not list(artifacts.evidence_dir("toy", root).iterdir())
