"""Results layer: migration, bounded meaning-following, intervals, fetch, ownership, site checks."""
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from decisionlift.evaluations.A import meaning_swap as ms
from decisionlift.results import artifacts, migrate, ownership, store, summaries
from decisionlift.results.metrics import bootstrap_interval, interval_entry
from decisionlift.results.schema import (
    Component,
    Configuration,
    Cost,
    DatasetRef,
    Provenance,
    ScoreRecord,
)
from decisionlift.results.verification import provenance_problems

COMMIT = "1" * 40


def gate_record(suite, provenance):
    return ScoreRecord(evaluation="0", evaluation_version=0, suite=suite,
                       component=Component("decision", "liquid", "rev"), dataset=DatasetRef(store.ALL_DATASETS, "inputs"),
                       configurations=(Configuration("before_extraction", None, None, "ok", {"accepted": 1}),),
                       cost=Cost(), provenance=provenance)


# ------------------------------------------------------------------ migration

def test_gate_migration_is_idempotent_keeps_values_and_installs_evidence(tmp_path, monkeypatch):
    from decisionlift import suites
    from decisionlift.core.utils import paths

    outputs = tmp_path / "output"
    receipt = outputs / "general" / "0" / "accepted_liquid.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({"accepted": True, "validation_identity": {"source_sha256": "f" * 64}}), encoding="utf-8")
    checksum = artifacts.sha256_file(receipt)
    monkeypatch.setattr(paths, "outputs_dir", lambda: outputs)
    suite = replace(suites.load(), name="toy", gates=("0",), evaluations=())
    root = tmp_path / "results"
    legacy = gate_record("toy", Provenance("unknown", {"0": 0}, "2026-10-30", ["1"],
                                           {"output/general/0/accepted_liquid.json": checksum}))
    store.write_record(legacy, root)
    lines = []
    result = migrate.migrate(suite, root, collect=False, out=lines.append)
    assert result["statuses"] == {"superseded": 1} and not result["differing"]
    (path, migrated), = store.iter_records("toy", root)
    assert migrated.configurations == legacy.configurations
    assert migrated.provenance.commit == migrate.gate_commit("0") and len(migrated.provenance.commit) == 40
    assert migrated.provenance.origin == "historical_conversion"
    assert migrated.provenance.versions["source_sha256"] == "f" * 64
    assert migrated.provenance.artifact_checksums == {artifacts.evidence_key(checksum): checksum}
    assert (artifacts.evidence_dir("toy", root) / checksum).read_bytes() == receipt.read_bytes()
    assert not (root / "toy" / "superseded").exists()  # replaced files stay in Git history
    assert provenance_problems(migrated) == []
    again = migrate.migrate(suite, root, collect=False, out=lines.append)
    assert again["statuses"] == {"unchanged": 1}
    # A missing original evidence file is reported and blocks the migration.
    store.write_record(legacy, root, supersede=True, archive=False)
    receipt.unlink()
    with pytest.raises(SystemExit, match="refused"):
        migrate.migrate(suite, root, collect=False, out=lines.append)


def test_numeric_identity_includes_renamed_and_moved_values():
    def a1(config):
        return replace(gate_record("toy", Provenance(COMMIT, {}, "now", [])), evaluation="A1", configurations=config)

    old = [a1((Configuration("profile", None, "joint", "ok", {"ece": .1, "consensus_agreement": .6}),
               Configuration("meaning_swap", None, "all_requests", "ok", {"meaning_following": -.2})))]
    moved = (Configuration("profile", None, "joint", "ok", {"ece": .1}),
             Configuration("consensus/open_weight-abc", None, "joint", "ok", {"consensus_agreement": .6}),
             Configuration("meaning_swap", None, "all_requests", "ok", {"meaning_following_ratio": -.2,
                                                                         "meaning_following_rate": .4}))
    old = [replace(old[0], evaluation="A1", configurations=old[0].configurations[:1]),
           replace(old[0], evaluation="A2", configurations=old[0].configurations[1:])]
    new = [replace(old[0], configurations=moved[:2]), replace(old[1], configurations=moved[2:])]
    report = migrate.compare(old, new)
    assert report["moved"] == 2 and report["differing"] == [] and report["compared"] == 3
    changed = [new[0], replace(new[1], configurations=(replace(moved[2], metrics={"meaning_following_ratio": -.3}),))]
    assert migrate.compare(old, changed)["differing"]


# ------------------------------------------------------------------ bounded meaning-following

def test_follow_outcomes_and_bounded_rate_edge_cases():
    follow, ignore, tie = ([.9, .1], [.1, .9]), ([.9, .1], [.9, .1]), ([.9, .1], [.5, .5])
    flat = ([.5, .5], [.2, .8])  # uninformative: reversing a uniform answer changes nothing
    outcomes = ms.follow_outcomes([follow, ignore, tie, flat], "binary_probability")
    assert [o for _, o in outcomes] == [1.0, 0.0, 0.5, 0.5]
    assert outcomes[0][0] == pytest.approx(.8) and outcomes[3][0] == 0
    metrics, ci = ms.bounded_summary(outcomes, resamples=200, seed=0)
    assert metrics == {"meaning_following_rate": .5, "informative_requests": 3, "informative_rate": .75}
    assert ci["meaning_following_rate"]["unit"] == "informative_request" and 0 <= ci["meaning_following_rate"]["lower"] <= .5
    assert ms.bounded_summary(outcomes, resamples=200, seed=0) == (metrics, ci)  # fixed seed
    none, empty = ms.bounded_summary([outcomes[3]], resamples=200, seed=0)
    assert none["meaning_following_rate"] is None and none["informative_requests"] == 0 and empty == {}
    one, single = ms.bounded_summary(outcomes[:1], resamples=200, seed=0)
    assert one["meaning_following_rate"] == 1 and single == {}  # one request has no interval
    assert ms.bounded_summary([], resamples=10, seed=0)[0]["informative_rate"] is None
    # Ordered answers reverse their order; a symmetric answer is uninformative.
    low = [.6, .2, .1, .1, 0, 0, 0, 0, 0]
    middle = [0, 0, .1, .2, .4, .2, .1, 0, 0]
    ordered = ms.follow_outcomes([(low, low[::-1]), (middle, middle)], "ordered_choice")
    assert ordered[0][1] == 1.0 and ordered[1][0] == 0


# ------------------------------------------------------------------ intervals

def test_shared_bootstrap_helper_is_seeded_and_paired():
    values = np.array([.1, .4, .2, .9, .5])
    assert bootstrap_interval(values, resamples=500, seed=3) == bootstrap_interval(values, resamples=500, seed=3)
    assert all(np.isnan(bootstrap_interval([1.0], resamples=10, seed=0)))
    assert interval_entry(np.nan, 1, unit="dataset", resamples=10, seed=0) is None
    entry = interval_entry(.1, .2, unit="dataset", resamples=10, seed=0)
    assert entry["method"] == "percentile_bootstrap" and entry["seed"] == 0
    per_dataset = pd.DataFrame([{"evaluation": "A2", "kind": "decision", "component": c, "dataset": d, "arm": "a",
                                 "variant": None, "metric": "m", "value": v}
                                for c, offset in (("x", 0), ("y", .1), ("z", .3)) for d, v in
                                zip("pqrs", np.array([.1, .2, .3, .4]) + offset)])
    behaviour = pd.DataFrame({"component": ["x", "y", "z"], "axis": "ax", "status": ["measured", "measured", "partial"]})
    config = {"axes": {"ax": {"evaluation": "A2", "arm": "a", "metric": "m", "better": "lower"}},
              "interval": {"resamples": 300, "seed": 0}}
    table = summaries.model_differences(per_dataset, pd.DataFrame(), [], config, behaviour, [])
    row, = table.itertuples()  # z is partial and takes no part
    assert (row.component_a, row.component_b, row.datasets, row.better) == ("x", "y", 4, "lower")
    assert row.difference == pytest.approx(-.1) and row.ci_low == pytest.approx(-.1) and row.ci_high == pytest.approx(-.1)


def test_qualification_maps_real_gate_statuses():
    assert summaries.qualification(pd.Series(["accepted", "accepted"])) == "verified"
    assert summaries.qualification(pd.Series(["accepted", "self_reported"])) == "self_reported"
    assert summaries.qualification(pd.Series(["self_reported", "no_record"])) == "no_record"
    assert summaries.qualification(pd.Series(["accepted", "not_accepted"])) == "not_accepted"


def test_cost_check_tolerates_a_column_of_missing_values():
    from decisionlift.reporting import benchmark

    tables = {"leaderboard": pd.DataFrame({"component": ["a"]}),
              "behaviour": pd.DataFrame({"axis": [], "status": []}),
              "cost": pd.DataFrame({"component": ["a"], "gpu_seconds_per_1000_requests": [None]}, dtype=object),
              "predictor_matrix": pd.DataFrame({"gain": [None]}, dtype=object), "_sources": {}}
    assert benchmark.measured(tables) == {"utility": False, "axes": [], "cost": False, "matrix": False}


# ------------------------------------------------------------------ provenance and ownership

def test_records_name_a_commit_and_native_records_a_clean_tree():
    native = gate_record("toy", Provenance(COMMIT, {}, "now", [], dirty=False))
    assert provenance_problems(native) == []
    assert provenance_problems(replace(native, provenance=replace(native.provenance, dirty=None)))
    assert provenance_problems(replace(native, provenance=replace(native.provenance, dirty=True)))
    assert provenance_problems(replace(native, provenance=replace(native.provenance, commit="unknown")))
    historical = replace(native, provenance=replace(native.provenance, dirty=None, origin="historical_conversion"))
    assert provenance_problems(historical) == []
    dirty = replace(historical, provenance=replace(historical.provenance, dirty=True))
    assert provenance_problems(dirty)


def test_path_ownership_allows_only_own_record_additions_and_edits():
    changes = [("A", "results/s/B1/mine/D.json"), ("M", "results/s/B1/mine/E.json")]
    owned = ownership.owned_components(changes, {"mine": {123}}, 123)
    assert owned == {"mine"} and ownership.ownership_problems(changes, owned) == []
    code = [("A", "decisionlift/models/decision/mine.py")]
    assert not ownership.ownership_problems(code, owned)
    assert ownership.ownership_problems(changes + code, owned)
    assert ownership.ownership_problems(changes + [("M", ".github/workflows/results.yml")], owned)
    assert ownership.owned_components([("A", "results/s/B1/new/D.json")], {}, 123) == {"new"}
    assert ownership.owned_components(changes, {"mine": {456}}, 123) == set()
    bad = [("M", "results/s/B1/theirs/D.json"), ("D", "results/s/B1/mine/D.json"),
           ("M", "decisionlift/suites/attestations/s.json"), ("R100", "results/s/B1/mine/F.json")]
    problems = ownership.ownership_problems(bad, {"mine"})
    assert len(problems) == 4
    assert any("does not own" in p for p in problems) and any("never deletes" in p for p in problems)
    assert any("attestations" in p for p in problems)
    assert ownership.record_component("results/s/artifacts/evidence/x.json") is None


def test_release_metadata_and_case_collisions_are_never_new_submissions():
    changes = [("D", "results/s/superseded/x/D.json"), ("M", "results/s/summaries/leaderboard.csv"),
               ("A", "results/s/B1/mine/sub/D.json"), ("A", "results/s/B1/mine/D.JSON"),
               ("A", "Results/s/B1/mine/D.json"), ("M", "decisionlift/suites/new.yaml"),
               ("A", "results/s/B1/Strands/D.json"), ("A", "results/s/B1/strands./D.json")]
    owned = ownership.owned_components(changes, {"strands": set()}, 123)
    assert len(ownership.ownership_problems(changes, owned)) == len(changes)


# ------------------------------------------------------------------ fetch

def _bundle(tmp_path):
    from decisionlift import suites

    suite = replace(suites.load(), name="toy", hub={"dataset": "owner/decisionlift-results"})
    root = tmp_path / "local"
    evidence = tmp_path / "evidence.txt"
    evidence.write_text("measurement", encoding="utf-8")
    checksums = artifacts.publish_evidence(evidence, root=root, suite="toy")
    store.write_record(gate_record("toy", Provenance(COMMIT, {}, "now", [], checksums, dirty=False)), root)
    folder = store.summaries_dir("toy", root)
    folder.mkdir(parents=True)
    (folder / "sources.json").write_text(json.dumps({"suite": "toy", "suite_version": suite.version,
                                                       "records": 1, "record_sha256": {
        p.relative_to(store.suite_root("toy", root)).as_posix(): store.record_sha256(p)
        for p in store.record_files("toy", root)}}), encoding="utf-8")
    artifacts.write_manifest(folder)
    from decisionlift.results import fetch

    published = tmp_path / "hub"
    fetch.stage("toy", root, published, artifacts=True)
    return suite, published, checksums


def test_full_bundle_never_exports_private_or_retired_artifacts(tmp_path):
    from decisionlift.results import fetch

    _bundle(tmp_path)
    root = tmp_path / "local"
    private = root / "toy/artifacts/evidence/unrelated.log"
    private.write_bytes(b"private")
    stale = artifacts.publish_evidence(private, root=root, suite="toy")
    bundle = fetch.stage("toy", root, tmp_path / "public", artifacts=True)
    assert not list(bundle.rglob(private.name)) and not any((bundle / key).exists() for key in stale)
    assert fetch.bundle_problems(bundle, artifacts=True) == []
    for path in ["evidence/log", "predictions/log", "responses/log"]:
        member = bundle / "artifacts" / path
        member.parent.mkdir(exist_ok=True)
        member.write_bytes(b"unlisted")
    assert sum("unreferenced artifact" in p for p in fetch.bundle_problems(bundle, artifacts=True)) == 3


@pytest.mark.parametrize("bad", [{"suite_version": -1}, {"records": 7}, {"suite": "different"}])
def test_full_fetch_rejects_an_inconsistent_summary_inventory(tmp_path, bad):
    from decisionlift.results import fetch

    suite, published, _ = _bundle(tmp_path)
    sources = published / "toy" / "summaries" / "sources.json"
    sources.write_text(json.dumps({**json.loads(sources.read_bytes()), **bad}), encoding="utf-8")
    artifacts.write_manifest(sources.parent)
    with pytest.raises(SystemExit, match="Summary inventory"):
        fetch.fetch(suite, tmp_path / "copy", artifacts=True, snapshot=lambda *args: published)
    assert not (tmp_path / "copy").exists()


def test_fetch_verifies_and_installs_a_published_bundle(tmp_path):
    from decisionlift.results import fetch

    suite, published, checksums = _bundle(tmp_path)
    calls = []

    def snapshot(repo, revision, patterns, target):  # stands in for huggingface_hub
        calls.append((repo, revision, patterns))
        shutil.copytree(published, target, dirs_exist_ok=True)
        if not any(p.endswith("artifacts/**") for p in patterns):
            shutil.rmtree(Path(target) / "toy" / "artifacts")
        return target

    target = tmp_path / "fetched"
    assert fetch.fetch(suite, target, snapshot=snapshot) == 3
    assert calls[0][0] == "owner/decisionlift-results" and calls[0][1] is None
    assert len(store.record_files("toy", target)) == 1
    assert fetch.fetch(suite, target, artifacts=True, revision="v1", snapshot=snapshot) == 4
    assert calls[-1][2][-1] == "toy/artifacts/**"
    key, = checksums
    assert (store.suite_root("toy", target) / key).is_file()
    # Tampering with a record, or a missing evidence file, blocks installation.
    record, = (published / "toy" / "records").rglob("*.json")
    original = record.read_bytes()
    record.write_bytes(original.replace(b'"accepted": 1', b'"accepted": 0'))
    with pytest.raises(SystemExit, match="checksum differs"):
        fetch.fetch(suite, tmp_path / "other", snapshot=snapshot)
    record.write_bytes(original)
    for path in (published / "toy" / "artifacts").rglob("*"):
        if path.is_file():
            path.unlink()
    with pytest.raises(SystemExit, match="missing"):
        fetch.fetch(suite, tmp_path / "other", artifacts=True, snapshot=snapshot)
    with pytest.raises(SystemExit, match="names no published dataset"):
        fetch.fetch(replace(suite, hub={}), tmp_path / "other", snapshot=snapshot)


# ------------------------------------------------------------------ site

def test_inline_summary_round_trip_and_html_boundary():
    import base64
    import gzip

    from decisionlift.reporting import site

    edge = "</script> & Δ"
    plain = site._inline_summary({"label": edge})
    assert "<" not in plain and json.loads(plain)["label"] == edge
    records = {"datasets": [{"terms": edge}], "rows": [[i, i / 7, edge, None] for i in range(32_000)]}
    payload = site._inline_summary(records)
    assert payload == site._inline_summary(records)
    assert "<" not in payload and len(payload) < len(json.dumps(records)) / 2
    metadata = json.loads(payload)
    assert metadata["datasets"] == records["datasets"]
    blob = base64.b64decode(metadata.pop("tables_gzip"), validate=True)
    assert {**metadata, **json.loads(gzip.decompress(blob))} == records
    with pytest.raises(ValueError):
        site._inline_summary({"rows": [float("nan")]})


def test_site_script_parses_and_files_are_checksummed(tmp_path):
    from decisionlift import suites
    from decisionlift.reporting import site

    node = shutil.which("node")
    script = site.PAGE.split('<script>\n', 1)[1].split("</script>", 1)[0]
    if node:
        path = tmp_path / "page.js"
        path.write_text(script, encoding="utf-8")
        subprocess.run([node, "--check", str(path)], check=True)
    tables = summaries.build(suites.load(), store.default_root())
    index = site.build(tables, tmp_path / "site", hub={"dataset": "owner/results"})
    assert artifacts.verify_manifest(index.parent) == []
    card = (index.parent / "README.md").read_text(encoding="utf-8")
    front = card.split("---")[1]
    assert "tags:" in front and "- owner/results" in front and "license: mit" in front
    assert "not relicensed" in card
    assert "Licence unverified" in card or all(d.get("licence") for d in tables["_sources"]["datasets"])
    assert "meaning-following rate" in site.PAGE and "model_differences" in site.TABLES


# ------------------------------------------------------------------ B scorer cost

@pytest.mark.parametrize("measured", [True, False])
def test_scorer_records_gpu_time_and_tokens_when_every_fold_reports_them(tmp_path, measured):
    from decisionlift.results import scoring

    ids = [f"r{i}" for i in range(6)]
    labels = pd.Series(np.arange(6.), index=ids)
    folds = {i: set(ids[2 * i:2 * i + 2]) for i in range(3)}
    for i in range(3):
        execution = {"wall_seconds": 10.0, "cpu_seconds": 5.0, "hardware": "b200",
                     **({"gpu_seconds": 2.5, "tokens": 100, "requests": 2} if measured or i else {})}
        frame = pd.DataFrame({"row_id": ids[2 * i:2 * i + 2], "prediction": [2.0 * i, 2.0 * i + 1]})
        artifacts.write_predictions(tmp_path, frame, fold=i, evaluation="B1", component="toy", component_kind="decision",
                                    dataset="example", arm="decision", predictor="linear", task_type="regression",
                                    extra={"component_revision": "v1", "dataset_revision": "v1", "evaluation_version": 1,
                                           "execution": execution})
    record, = scoring.score_artifacts(tmp_path, suite="toy", evaluation="B1", evaluation_version=1,
                                      revisions={"toy": "v1"}, dataset_revisions={"example": "v1"},
                                      labels=lambda _: labels, test_folds=lambda _: folds)
    assert record.cost.wall_seconds == 30 and record.cost.hardware == "b200"
    if measured:
        assert (record.cost.gpu_seconds, record.cost.tokens, record.cost.requests) == (7.5, 300, 6)
        assert type(record.cost.tokens) is int
    else:
        assert record.cost.gpu_seconds is None and record.cost.tokens is None
