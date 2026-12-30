"""Reproduce the external-submission, cross-platform and archival release contracts."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from decisionlift import api, cli, suites
from decisionlift.core import registry
from decisionlift.evaluations.A import robustness
from decisionlift.platform.vsc.probe_recovery import accounting_rows, fold_task
from decisionlift.reporting import benchmark, site
from decisionlift.results import artifacts, summaries


def test_plan_and_dispatch_respect_the_explicit_suite(monkeypatch, capsys):
    import sys

    from decisionlift.evaluations.common import campaign

    suite = SimpleNamespace(name="small", datasets=("one",), evaluations=("B1",), gates=())
    monkeypatch.setattr(suites, "load", lambda name: suite)
    arms = [{"phase": "B1", "dataset_id": name, "model": "linear", "feature_set": "structured_only",
             "width_status": "supported"} for name in ("one", "two")]
    evaluation = SimpleNamespace(cohort_cells=lambda cohort: set(), accepts_suite_argument=True,
                                 entry_points=("decisionlift.evaluations.common.campaign",),
                                 plan=lambda **kw: {"datasets": ["one", "two"], "arms": arms, **kw})
    monkeypatch.setattr(registry, "evaluation", lambda name: evaluation)
    assert cli.main(["run", "B1", "--suite", "small", "--plan", "--", "--cohort", "open_weight"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["datasets"] == ["one"] and plan["arms"] == arms[:1] and plan["cohort"] == "open_weight"
    with pytest.raises(SystemExit, match="outside suite"):
        cli.main(["run", "B2", "--suite", "small", "--plan"])
    monkeypatch.setattr(campaign, "benchmark_plan", lambda **kw: arms)
    executed = []
    monkeypatch.setattr(campaign, "run_arm", lambda arm, **kwargs: executed.append(arm))
    monkeypatch.setattr(sys, "argv", ["campaign", "--suite", "small", "--phase", "B1", "--execute"])
    campaign.main()
    assert executed == arms[:1]


@pytest.mark.parametrize(("phase", "component", "kind"), [("B1", "linear", "predictor"), ("B3", "e5_small_v2_tar", "encoder")])
def test_estimator_and_tar_folds_can_be_published_and_scored(phase, component, kind, tmp_path, monkeypatch):
    from decisionlift.core.utils import paths
    from decisionlift.evaluations.common import protocol
    from decisionlift.results import scoring

    revisions = cli._revisions()
    assert all(revisions[name] for name in registry.predictors())
    revision = registry.component_revision(registry.component(component), required=True)
    with pytest.raises(ValueError, match="non-empty component revision"):
        registry.component_revision(SimpleNamespace(name="unversioned"), required=True)
    dataset = "REG_TEXT_BOOK_READABILITY"
    meta = SimpleNamespace(dataset_id=dataset, task_type="regression", classes=[])
    rows = [f"csv:{n}" for n in range(10)]
    labels = pd.Series(np.arange(10, dtype=float), index=rows)
    folds = {i: set(rows[i * 2:i * 2 + 2]) for i in range(5)}
    source = tmp_path / "outer.json"
    source.write_text(json.dumps({"timing": {}, "run": {"commit": "a" * 40, "dirty": False}}))
    root = tmp_path / "predictions"
    monkeypatch.setattr(paths, "fold_predictions_dir", lambda _phase: root)
    spec = {"component": component, "component_kind": kind, "arm": "baseline" if phase == "B1" else "tar"}
    for fold in folds:
        held_out = sorted(folds[fold])
        frame = pd.DataFrame({"row_id": held_out, "prediction": labels.loc[held_out].tolist()})
        monkeypatch.setattr(protocol, "read_predictions", lambda _, saved=frame: saved)
        protocol._write_prediction_artifact(spec, source, meta, phase, "linear", fold, None,
                                           {"split_id": "outer", "checkpoint_id": "predictor",
                                            "feature_artifact_ids": [f"bundle-{fold}"]})
    kwargs = dict(suite="fixture", evaluation=phase, evaluation_version=registry.evaluation(phase).version(),
                  revisions=revisions, dataset_revisions={dataset: registry.dataset(dataset).meta.revision},
                  labels=lambda _: labels, test_folds=lambda _: folds)
    assert scoring.score_artifacts(root, datasets={"different_dataset"}, **kwargs) == []
    record, = scoring.score_artifacts(root, **kwargs)
    assert record.component.revision == revision and record.configurations[0].metrics["r2"] == 1
    assert scoring.recompute(record, root, labels=lambda _: labels, test_folds=lambda _: folds) == []
    with pytest.raises(ValueError, match="component_revision"):
        scoring.score_artifacts(root, **{**kwargs, "revisions": {component: "different"}})


def test_response_release_extends_one_model_without_rewriting_the_first(tmp_path, monkeypatch):
    import shutil
    import sqlite3

    from decisionlift.results import fetch, response_release, store

    suite = SimpleNamespace(name="toy", version=1, datasets=["dataset"])
    database = tmp_path / "dataset.sqlite3"
    out = tmp_path / "release"
    features = pd.DataFrame({"row_id": ["r"], "p": [.35]}).to_parquet(index=False)
    links = pd.DataFrame({"row_id": ["r"], "group": ["text"], "request_key": ["k"],
                          "status": ["ok"]}).to_parquet(index=False)
    hashes = {"features.parquet": artifacts.sha256_bytes(features), "requests.parquet": artifacts.sha256_bytes(links)}
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE feature_artifacts (artifact_id TEXT, manifest_json TEXT, features_parquet BLOB, requests_parquet BLOB)")
        for model in ["first", "extra"]:
            for view in ["joint", "per_column"]:
                identity = {"provider": model, "model": model, "version": "v1", "data_identity": "d",
                            "dataset_id": "dataset", "representation": view, "settings_sha256": "a" * 64,
                            "include_non_text_features": False}
                key = artifacts.sha256_bytes((model + view).encode())
                manifest = {"status": "complete", "identity": identity, "artifact_id": key,
                            "row_count": 1, "feature_columns": ["p"], "sha256": hashes}
                db.execute("INSERT INTO feature_artifacts VALUES (?,?,?,?)", (key, json.dumps(manifest), features, links))
        # Validation prefixes and superseded releases must never be published.
        for marker in ("validation_only", "superseded"):
            row = {**manifest, "artifact_id": artifacts.sha256_bytes(marker.encode())}
            if marker == "validation_only":
                row["purpose"] = marker
            else:
                row["identity"] = {**identity, "version": "old"}
            db.execute("INSERT INTO feature_artifacts VALUES (?,?,?,?)",
                       (row["artifact_id"], json.dumps(row), features, links))
    records = [(None, SimpleNamespace(component=SimpleNamespace(kind="decision", name=name, revision="v1"),
                                      dataset=SimpleNamespace(name="dataset"))) for name in ("first", "extra")]
    monkeypatch.setattr(store, "iter_records", lambda *a, **k: iter(records))
    response_release.export_suite(suite, tmp_path, out, tmp_path, components=["first"])
    index = store.response_index_path("toy", tmp_path)
    known_good = index.read_bytes()
    ahead = out / "extra.zip"
    ahead.write_bytes(b"pack arrived before its index")
    with pytest.raises(ValueError, match="archive already exists"):
        response_release.export_suite(suite, tmp_path, out, tmp_path, components=["extra"])
    assert index.read_bytes() == known_good and not (out / "extra").exists()
    assert ahead.read_bytes() == b"pack arrived before its index"
    ahead.unlink()
    # A contributor may have the tracked index but none of the first participant's files.
    with sqlite3.connect(database) as db:
        key = artifacts.sha256_bytes(b"extrajoint")
        (raw,) = db.execute("SELECT manifest_json FROM feature_artifacts WHERE artifact_id=?", (key,)).fetchone()
        for change in ("input", "labels", "row_ids"):
            altered = json.loads(raw)
            table, mapping = features, links
            if change == "input":
                altered["identity"]["data_identity"] = "another-dataset"
            elif change == "labels":
                altered["class_labels"] = ["second", "first"]
            else:
                table = pd.DataFrame({"row_id": ["other"], "p": [.35]}).to_parquet(index=False)
                mapping = pd.DataFrame({"row_id": ["other"], "group": ["text"], "request_key": ["k"],
                                        "status": ["ok"]}).to_parquet(index=False)
                altered["sha256"] = {"features.parquet": artifacts.sha256_bytes(table),
                                     "requests.parquet": artifacts.sha256_bytes(mapping)}
            update = "UPDATE feature_artifacts SET manifest_json=?,features_parquet=?,requests_parquet=? WHERE artifact_id=?"
            db.execute(update, (json.dumps(altered), table, mapping, key))
            db.commit()
            with pytest.raises(ValueError, match="dataset identity or class order"):
                response_release.export_suite(suite, tmp_path, tmp_path / "contributor", tmp_path, components=["extra"])
            assert index.read_bytes() == known_good
        db.execute(update, (raw, features, links, key))
    before = {p: p.stat().st_mtime_ns for p in (out / "first").rglob("*.parquet")}
    document = response_release.export_suite(suite, tmp_path, out, tmp_path, components=["extra"])
    assert document["models"] == 2 and len(document["artifacts"]) == 4
    assert before and all(p.stat().st_mtime_ns == t for p, t in before.items())
    assert not (out / "response-index.json").exists()
    assert all(p.parent == out / ".locks" for p in out.rglob("*.lock"))
    assert response_release.verify_response_release(store.response_index_path("toy", tmp_path), out) == 4
    # A clean checkout has the tracked index but no bulky Parquet files. Recreate only
    # the participant requested, without rewriting the index or running a model.
    index = store.response_index_path("toy", tmp_path)
    original = index.read_bytes()
    summaries_dir = store.summaries_dir("toy", tmp_path)
    summaries_dir.mkdir(parents=True)
    (summaries_dir / "sources.json").write_text('{"record_sha256": {}}', encoding="utf-8")
    artifacts.write_manifest(summaries_dir)
    installed = index.parent / "artifacts" / "responses"
    shutil.copytree(out, installed)
    (installed / "response-index.json").write_text("obsolete", encoding="utf-8")
    (installed / "extra.tmp").write_text("unpublished", encoding="utf-8")
    published = fetch.stage("toy", tmp_path, tmp_path / "share", artifacts=True)
    def snapshot(repo, revision, patterns, target):
        assert repo == "owner/toy" and revision == "a" * 40
        assert patterns == ["toy/response-index.json", "toy/artifacts/responses/first/dataset/joint__*/*"]
        return published.parent

    target = tmp_path / "one"
    selection = dict(component="first", dataset="dataset", representation="joint")
    for _ in range(2):
        assert fetch.fetch_features(suite, target, repo="owner/toy", revision="a"*40, snapshot=snapshot,
                                    **selection) == 5
    assert len(list(target.rglob("*.parquet"))) == 2
    from decisionlift.api import feature_inventory

    inventory = feature_inventory(suite="toy", root=target, verify=True)
    assert sorted(row["local_status"] for row in inventory) == ["absent"] * 3 + ["verified"]
    block = response_release.load_features(target / "toy" / index.name, target / "toy/artifacts/responses",
                                           **selection, data_identity="d", row_ids=["r"])
    assert block.loc["r", "p"] == .35
    from decisionlift.api import released_features

    joined = released_features(**selection, root=target, suite="toy", row_ids=["r"], data_identity="d", revision="v1")
    pd.testing.assert_frame_equal(joined, block)
    with pytest.raises(ValueError, match="revision"):
        released_features(**selection, root=target, suite="toy", revision="wrong")
    assert (published / index.name).read_bytes() == original
    assert not (published / "artifacts" / "responses" / "response-index.json").exists()
    assert not (published / "artifacts" / "responses" / "extra.tmp").exists()
    assert fetch.bundle_problems(published, artifacts=True) == []
    next(published.rglob("features.parquet")).write_bytes(b"damaged")
    assert any("response-index" in problem for problem in fetch.bundle_problems(published, artifacts=True))
    with pytest.raises(ValueError, match="empty directory"):
        fetch.stage("toy", tmp_path, tmp_path / "share")
    packed = tmp_path / "portable"
    response_release.export_suite(suite, tmp_path, packed, tmp_path, components=["first"], pack_new=True)
    assert (packed / "first.zip").is_file() and not (packed / "first").exists()
    assert response_release.verify_response_release(index, packed, components=["first"]) == 2
    assert index.read_bytes() == original
    copy = tmp_path / "second-machine"
    response_release.export_suite(suite, tmp_path, copy, tmp_path, components=["first"])
    assert index.read_bytes() == original and not (copy / "extra").exists()
    selection = dict(component="first", dataset="dataset", representation="joint")
    frame = response_release.load_features(index, copy, row_ids=["r"], **selection)
    assert frame.loc["r", "p"] == .35 and frame.attrs["decisionlift"]["revision"] == "v1"
    identity = frame.attrs["decisionlift"]["data_identity"]
    response_release.load_features(index, copy, data_identity=identity, **selection)
    with pytest.raises(ValueError, match="data_identity"):
        response_release.load_features(index, copy, data_identity="another-revision", **selection)
    for bad in (["other"], ["r", "r"], []):
        with pytest.raises(ValueError, match="row_ids"):
            response_release.load_features(index, copy, row_ids=bad, **selection)
    block = next(copy.rglob("joint__*/features.parquet"))
    metadata = block.parent / "identity.json"
    original_metadata = metadata.read_bytes()
    metadata.write_text(json.dumps({**json.loads(original_metadata), "class_labels": [1, 0]}))
    artifacts.write_manifest(block.parent)
    with pytest.raises(ValueError, match="metadata differs"):
        response_release.load_features(index, copy, **selection)
    metadata.write_bytes(original_metadata)
    artifacts.write_manifest(block.parent)
    block.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="invalid response"):
        response_release.export_suite(suite, tmp_path, copy, tmp_path, components=["first"])
    assert block.read_bytes() == b"damaged"
    with pytest.raises(ValueError, match="invalid response"):
        response_release.load_features(index, copy, **selection)
    with sqlite3.connect(database) as db:
        db.execute("DELETE FROM feature_artifacts WHERE artifact_id=?", (artifacts.sha256_bytes(b"firstjoint"),))
    with pytest.raises(ValueError, match="source differs"):
        response_release.export_suite(suite, tmp_path, out, tmp_path, components=["first"])


def test_one_hosted_provider_never_uses_another_providers_client(monkeypatch):
    received = []
    backend = api.HostedBackend("toy", lambda *_a, **_kw: None, received.append)
    monkeypatch.setattr(registry, "discover", lambda kind: {"toy": backend})
    assert cli.main(["hosted", "toy", "--dataset", "bounded"]) == 0
    assert received == [["--dataset", "bounded"]]


def test_cell_checks_owner_kind_revision_and_dataset_before_publication(tmp_path, monkeypatch):
    from dataclasses import replace

    from decisionlift.results.schema import Component, DatasetRef
    from tests.test_results_schema import record

    suite = suites.load()
    name = "liquid"
    dataset = suite.datasets[0]
    revision = registry.decision_model(name).revision
    dataset_revision = registry.dataset(dataset).meta.revision
    item = replace(record(), evaluation_version=1, component=Component("decision", name, revision),
                   dataset=DatasetRef(dataset, dataset_revision))
    current = [item]
    evaluation = SimpleNamespace(name="B1", group="B", version=lambda: 1,
                                 components=lambda: {"decision": [name]}, cell=lambda **kw: current[0])
    monkeypatch.setattr(registry, "evaluation", lambda _name: evaluation)
    args = SimpleNamespace(root=tmp_path, suite=suite.name, evaluation="B1", component=name, dataset=dataset)
    for bad in (replace(item, component=Component("predictor", name, revision)),
                replace(item, component=Component("decision", name, "wrong")),
                replace(item, dataset=DatasetRef(dataset, "wrong"))):
        current[0] = bad
        with pytest.raises(ValueError, match="kind or revision|dataset revision"):
            cli._cell(args)
    assert not list(tmp_path.rglob("*.json"))
    current[0] = item
    with pytest.raises(ValueError, match="verifiable evidence"):
        cli._cell(args)
    from decisionlift.results.artifacts import publish_evidence
    sample = tmp_path / "source.txt"
    sample.write_text("test measurement", encoding="utf-8")
    checksums = publish_evidence(sample, root=tmp_path, suite=suite.name, name="source.txt")
    current[0] = replace(item, provenance=replace(item.provenance, artifact_checksums=checksums))
    assert cli._cell(args) == 0


def test_standalone_and_sparse_retries_preserve_original_index(tmp_path):
    rows = "77|COMPLETED|0:0\n77_2|TIMEOUT|0:0\n77_2.batch|FAILED|1:0\n777_2|COMPLETED|0:0"
    assert accounting_rows(rows, "77_2", 102) == {102: ("TIMEOUT", "0:0")}
    assert accounting_rows(rows, "77", 2) == {2: ("TIMEOUT", "0:0")}
    with pytest.raises(ValueError, match="No accounting record"):
        accounting_rows(rows, "77", 3)
    assert accounting_rows("77|COMPLETED|0:0","77",102) == {102: ("COMPLETED", "0:0")}
    scope = tmp_path / "scope.json"
    scope.write_text(json.dumps({"datasets": ["a", "b"], "encoders": ["small", "large"]}))
    checksum = artifacts.sha256_file(scope)
    assert fold_task(scope, checksum, 4, dataset="b", encoder="large") == ("b", "large", 4)
    with pytest.raises(ValueError, match="per-pair"):
        fold_task(scope, checksum, 5, dataset="b", encoder="large")


def test_profile_ranks_measure_models_only_and_preserve_ties():
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("Rendering this static site's profile requires JavaScript")
    # Execute the shipped renderer with a small DOM stand-in. Both interval endpoints extend
    # the drawing range, while only the three model values contribute to ranks.
    renderer = site.PAGE[site.PAGE.index("function drawProfile()"):].split("// --", 1)[0]
    fixture = r"""
const output = [], domains = [], values = {a: 2, b: 2, c: 1, missing: null};
const MEASURES = Object.fromEntries(["higher", "lower"].map(better =>
  [better, {key: better, name: better, has: true, log: false, better, values}]));
const D = {models: [], behaviour: Object.keys(MEASURES).flatMap(axis => [
  {component:"a", axis, value:2, ci_low:0.5, ci_high:3},
  {component:"b", axis, value:2, ci_low:1, ci_high:4}])};
const document = {getElementById: () => ({value:"a"})};
const fmt = String, label = String, color = () => "", extent = a => [Math.min(...a), Math.max(...a)];
const scale = (lo,hi) => {domains.push([lo,hi]); return x => x;};
const note = () => {}, profileDifferences = () => {};
const html = (tag, text) => {
  if (text) output.push(text);
  return {getBoundingClientRect: () => ({width: 350})};
};
const el = (tag, attrs, parent, text) => {if (text) output.push(text); return {};};
"""
    driver = "\ndrawProfile(); console.log(JSON.stringify({output, domains}));"
    result = subprocess.run([node, "-"], input=fixture + renderer + driver,
                            encoding="utf-8", capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr
    render = json.loads(result.stdout)
    assert render["domains"] == [[0.5, 4], [0.5, 4]]
    assert [s for s in render["output"] if " · rank " in s] == ["2 · rank 1 of 3", "2 · rank 2 of 3"]
    assert render["output"].count("95% interval 0.5 to 3") == 2


def test_external_suite_without_headline_collects_and_renders(tmp_path):
    suite = suites.Suite("toy", 1, "decisionlift.score/1", (), (), ())
    summaries.collect(suite, tmp_path)
    tables = summaries.load("toy", tmp_path)
    assert tables["_sources"]["headline"]["status"] == "not_configured"
    assert not tables["leaderboard"].shape[0]
    assert "toy" in benchmark.text_summary(tables)
    page = site.build(tables, tmp_path / "site")
    outputs = [page, page.parent / "README.md", *page.parent.glob("data/*.csv")]
    assert outputs and all(b"\r" not in p.read_bytes() for p in outputs)
    assert api.EvaluationSpec and api.Selection


def test_portable_evidence_verifies_after_moving_only_the_bundle(tmp_path, monkeypatch):
    from decisionlift.core.utils import paths

    source = tmp_path / "measurement.json"
    source.write_bytes(b'{"metric":0.84}')
    root = tmp_path / "published"
    mapping = api.publish_evidence(source, root=root, suite="toy", name="measure/receipt.json")
    source.unlink()
    destination = tmp_path / "mirror"
    root.rename(destination)
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path / "empty")
    record = SimpleNamespace(provenance=SimpleNamespace(artifact_checksums=mapping))
    evidence = destination / "toy/artifacts/evidence/sha256"
    assert cli._checksum_problems(record, {}, required=True, evidence=evidence) == ([], 1)


@pytest.mark.parametrize("packed", [False, True])
def test_variant_names_never_overwrite_another_recipe(tmp_path, packed):
    frame = pd.DataFrame({"row_id": ["r"], "prediction": [.3]})
    common = dict(evaluation="B1", component="d", component_kind="decision", dataset="set",
                  predictor="p", fold=0, task_type="regression")
    keys = [("joint", "per_column/32"), ("joint", "per_column-32"), ("joint__x", None), ("joint", "x"), ("Joint", None), ("joint", None)]
    files = [artifacts.write_predictions(tmp_path, frame, arm=a, variant=v, packed=packed, **common) for a, v in keys]
    assert len({str(p).casefold() for p in files}) == len(keys)
    for (arm, variant), path in zip(keys, files, strict=True):
        stored, meta = artifacts.read_predictions(path)
        assert meta["schema"] == artifacts.PREDICTION_SCHEMA
        assert (meta["arm"], meta["variant"]) == (arm, variant)
        np.testing.assert_equal(stored.prediction.to_numpy(), frame.prediction.to_numpy())


def test_mixed_legacy_and_compact_predictions_share_one_logical_inventory(tmp_path):
    import sqlite3
    from contextlib import closing

    frame = pd.DataFrame({"row_id": ["r"], "prediction": [.3]})
    common = dict(evaluation="B1", component="d", component_kind="decision", dataset="set",
                  arm="joint", predictor="p", task_type="regression")
    loose = artifacts.write_predictions(tmp_path, frame, fold=0, **common)
    assert artifacts.write_predictions(tmp_path, frame, fold=0, packed=True, exist_ok=True, **common) == loose
    (loose.parents[2] / "predictions.sqlite3").touch()  # Killed before the first transaction committed.
    member = artifacts.write_predictions(tmp_path, frame, fold=1, packed=True, **common)
    assert artifacts.write_predictions(tmp_path, frame, fold=1, exist_ok=True, **common) == member
    assert artifacts.prediction_files(tmp_path) == [loose, member]
    assert len(list(tmp_path.rglob("*.lock"))) == 1
    member.write_bytes(artifacts.prediction_bytes(member))
    with pytest.raises(ValueError, match="Duplicate"):
        artifacts.prediction_files(tmp_path)
    with pytest.raises(ValueError, match="Duplicate"):
        artifacts.read_predictions(member)
    member.unlink()
    with closing(sqlite3.connect(member.parents[2] / "predictions.sqlite3")) as db, db:
        db.execute("UPDATE folds SET member='../escape/fold_1.parquet'")
    with pytest.raises(ValueError, match="Invalid prediction member"):
        artifacts.prediction_files(tmp_path)


def test_an_external_a2_intervention_changes_only_its_declared_field(monkeypatch):
    handler = SimpleNamespace(eligible=lambda q, fields: bool(fields), align=lambda values: values[::-1],
                              transform=lambda p: {**p, "state": {**p["state"], "field": "changed"}})
    monkeypatch.setattr(registry, "discover", lambda kind: {"example": handler})
    config = robustness.load_yaml("A2")
    config["studies"]["perturb"] = {"handler": "example", "transformation": "example"}
    monkeypatch.setattr(robustness, "load_yaml", lambda name: config)
    original = {"question": {"text": "score?"}, "state": {"field": "original"}}
    assert robustness.intervene(original, "perturb", {"original": "score?"})["state"]["field"] == "changed"
    assert original["state"]["field"] == "original"
    monkeypatch.setattr(robustness, "response_features", lambda req, res: {"p_1": .1, "p_2": .9})
    assert robustness.readout({}, {}, "perturb") == [.9, .1]
    with pytest.raises(ValueError, match="transformation"):
        robustness.extension_handlers({"bad": {"handler": "missing", "transformation": "missing"}})


@pytest.mark.parametrize(("directory", "expected"), [
    ("datasets/upstream", "6470b729871398607619f11c978e5af5381bd5f2279e2a4f1c00935d7eb0b84b"),
    ("models/decision/runtimes/upstream", "560bf2d75880516e9ffbb65192b562fa42c37b880179fafa9f689888fc1967e5"),
    ("models/encoders/vendor", "b4d35d8ca5d175b5e41e274f7a499f109c2df7b0e8251327b47a73995450f45f"),
])
def test_publisher_sources_match_the_reviewed_git_snapshot(directory, expected):
    # These trees are text. Git records LF even in Windows checkouts with locally translated documentation.
    root = Path(__file__).resolve().parents[1] / "decisionlift" / directory
    result = hashlib.sha256()
    for file in sorted((p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts),
                       key=lambda p: p.relative_to(root).as_posix()):
        result.update(file.relative_to(root).as_posix().encode() + b"\0")
        result.update(hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).digest())
    assert result.hexdigest() == expected


def test_decision3_keeps_all_nine_levels_and_rejects_collapsed_keys_before_cache():
    from decisionlift.models.decision.runtimes.registry import ExtendedCounter

    counter = object.__new__(ExtendedCounter)
    counter.provider = "decision3"
    counter.cache_db = None
    counter.candidate = {"max_options": 9}
    counter.tokenizer = SimpleNamespace(encode=lambda text, **kw: [len(text)])
    counter.labels = []
    counter.renderer = SimpleNamespace(render=lambda tok, state, question, labels: "|".join(question["criteria"]),
                                       encode_split=lambda *args: ([], 1))
    levels = [{"score": i, "meaning": str(i)} for i in range(-4, 5)]
    payload = dict(state={"text": {"field": "sample"}},
                   question=dict(kind="ordered_choice", text="Rate it", allowed_answers=levels))
    prepared = counter.prepare(payload)
    assert prepared["keys"] == [str(i) for i in range(9)]
    assert prepared["ids"] == [len("-4|-3|-2|-1|0|1|2|3|4")]
    counter.cache_db = object()
    levels[-1]["meaning"] = levels[0]["meaning"]
    with pytest.raises(ValueError, match="distinct description"):
        counter.prepare(payload)


def test_sieve_requires_observed_native_token_usage():
    from decisionlift.models.decision.runtimes.arena import Runtime

    runtime = object.__new__(Runtime)
    runtime.provider, runtime.lengths = "sieve", []
    request = dict(questions={"one": {}}, state={})
    runtime.engine = lambda *args: ({}, None)
    with pytest.raises(ValueError, match="native token counts"):
        runtime.predict(request)

    def engine(*args):
        runtime.lengths.extend([4, 8])
        return {}, None

    runtime.engine = engine
    assert runtime.predict(request)["usage"] == dict(input_tokens=8, output_tokens=0, total_forward_input_tokens=12)


# Cache identities in these runtimes are stable across relocations. Separately guard
# the implementation we reviewed. For numerical or prompt changes also version the
# runtime identity before replacing the corresponding reviewed source hash here.
@pytest.mark.parametrize(("filename", "expected"), [
    ("arena.py", "496fa68b273ca9b2ae73646d6afb6a490ef16ff8fe867da0f4c4813d31b672be"),
    ("extended.py", "da8b93393c43c348ebf1428c6bdf0f73fff73f810dd29e526fad85f7fc763901"),
    ("frontier.py", "6643d32030b587564882d139c020f5c207ff541bd4e41bb00fefe065e1c24a27"),
    ("glide.py", "a4b7686a9eb78122987cc352fd923bddd3305e50a1bf1eb9094f00fbecfd37f8"),
    ("liquid_lfm3.py", "f02a417a511dfc95e4f7fac262538c7bfa6bcfe4501aa26bd73c2d56a484ac1c"),
    ("open.py", "ec1a2a7ca0c1cdbdeabfdd2ca95d2c001d42a59afc176afb8fde684522c0c8be"),
    ("registry.py", "4885b681e862259cc51eb84be82ad00603b486780131737915acbfc564881d1e"),
])
def test_reviewed_decision_runtime_source(filename, expected):
    from decisionlift.core.provenance import source_hash

    root = Path(__file__).resolve().parents[1] / "decisionlift/models/decision/runtimes"
    assert source_hash(root / filename) == expected, "Review runtime and decide whether to version its cache identity"


def test_default_reexecution_records_the_seed_and_slurm_receipts_can_be_chained(tmp_path):
    from decisionlift.platform.vsc.cell_executor import SlurmExecutor

    plan = cli.reexecution_plan(tmp_path, "empty", None, None)
    assert type(plan["seed"]) is int
    assert cli.reexecution_plan(tmp_path, "empty", None, None, seed=plan["seed"]) == plan
    executor = SlurmExecutor()
    command = executor.command(["worker"], dependencies=["83;mindwell", "84;mindwell"])
    assert "--clusters=mindwell" in command and "--dependency=afterok:83:84" in command
    with pytest.raises(ValueError):
        executor.command(["worker"], dependencies=["83;mindwell", "84;wice"])


def test_discovery_return_is_isolated_and_includes_builtin_suites():
    assert "decisionlift-v1" in registry.discover("suites")
    assert registry.origin("suites", "decisionlift-v1").startswith("built in")
    registry.discover("predictors").clear()
    assert "catboost" in registry.predictors()


def test_zero_cost_and_unavailable_matrix_render_with_the_correct_measure():
    from matplotlib import pyplot as plt
    frame = pd.DataFrame([{"component": "example", "usd_per_row": 0.0, "hardware": None}])
    fig, _, _ = benchmark.cost_figure(frame, {}, "usd_per_row")
    try:
        assert fig.axes[0].get_xscale() == "linear"
        assert "usd per row" in fig.axes[0].get_xlabel()
        fig.canvas.draw()
    finally:
        plt.close(fig)
    fig, _, _ = benchmark.matrix_figure(pd.DataFrame([{"component": "example", "predictor": "linear",
                                                      "gain": np.nan}]), {}, ["linear"])
    try:
        assert any("No finite" in t.get_text() for t in fig.axes[0].texts)
        fig.canvas.draw()
    finally:
        plt.close(fig)


@pytest.mark.parametrize("with_init", [True, False])
def test_publisher_modules_can_import_siblings_without_changing_sys_path(tmp_path, monkeypatch, with_init):
    import importlib
    import sys

    from decisionlift.models._publisher import load_package

    name = "decisionlift_fixture_publisher"
    folder = tmp_path / name
    folder.mkdir()
    (folder / "helper.py").write_text("value = 7")
    if with_init:
        (folder / "__init__.py").write_text("from .helper import value")
    before = list(sys.path)
    # The fixture package is deliberately outside the interpreter's search path.
    for mod in (name, f"{name}.helper"):
        monkeypatch.setitem(sys.modules, mod, None)
        del sys.modules[mod]
    load_package(name, folder)
    assert importlib.import_module(f"{name}.helper").value == 7
    if with_init:
        assert sys.modules[name].value == 7
    load_package(name, folder)
    with pytest.raises(ValueError, match="different"):
        load_package(name, tmp_path)
    assert sys.path == before


def test_external_predictor_identity_covers_builder_and_runtime():
    from dataclasses import replace

    from decisionlift.models.predictors import linear
    from decisionlift.models.predictors._spec import PredictorPlugin

    plugin = PredictorPlugin(name="external_revision_test", family="main", categories=None,
                             cpu_only=True, order=100, builder=linear.build,
                             runtime_settings={"packages": {"sklearn": "fixture"}, "threads": 1})
    assert len(plugin.revision) == 64
    assert replace(plugin, runtime_settings={"threads": 2}).revision != plugin.revision
    assert replace(plugin, builder=lambda *a: None).revision == ""
    assert replace(plugin, release_revision="publisher-pin").revision == "publisher-pin"


def test_predictor_revisions_invalidate_external_fold_recipes_only(monkeypatch):
    from types import SimpleNamespace

    from decisionlift.evaluations.common import predictors

    runtime = {"packages": {"sklearn": "fixture"}, "threads": 1, "device": "cpu"}
    plugin = SimpleNamespace(name="new", revision="v1", runtime_settings=runtime)
    monkeypatch.setattr(predictors.registry, "predictor", lambda name: plugin)
    assert predictors.predictor_runtime_settings("linear", {"linear": {"runtime": runtime}}) == runtime
    before = predictors.predictor_runtime_settings("new", {})
    assert before["predictor_revision"] == "v1" and "predictor_revision" not in runtime
    plugin.revision = "v2"
    after = predictors.predictor_runtime_settings("new", {})
    assert predictors.predictor_settings_identity(before) != predictors.predictor_settings_identity(after)
    plugin.revision = ""
    with pytest.raises(ValueError, match="non-empty component revision"):
        predictors.predictor_runtime_settings("new", {})


def test_external_evaluation_without_yaml_has_an_unversioned_preview():
    from dataclasses import replace

    from decisionlift.core.spec import EvaluationSpec

    plugin = EvaluationSpec(name="example_external_no_yaml", group="B", title="Example", selects=())
    assert plugin.version() == 0
    assert replace(plugin, release_version=7).version() == 7
    with pytest.raises(FileNotFoundError):
        replace(plugin, config="missing_explicit_yaml").version()


def test_the_campaign_cli_resolves_suite_cohort_names_before_planning(monkeypatch):
    import sys

    from decisionlift.evaluations.common import campaign

    arm = {"phase": "B1", "dataset_id": "one", "model": "linear", "feature_set": "structured_only"}
    planned, executed = [], []
    monkeypatch.setattr(campaign, "benchmark_plan", lambda **kw: planned.append(kw["cohort"]) or [arm])
    monkeypatch.setattr(campaign, "run_arm", lambda arm, **kw: executed.append(kw["cohort"]))
    monkeypatch.delenv("DECISIONLIFT_DECISION_COHORT", raising=False)
    for given, key in ((["--cohort", "paper"], "open_weight"), ([], "open_weight"),
                       (["--cohort", "registered"], "registered")):
        monkeypatch.setattr(sys, "argv", ["campaign", *given, "--execute"])
        campaign.main()
        assert planned[-1] == executed[-1] == key
    suite = SimpleNamespace(name="custom", datasets=("one",), evaluations=("B1",), gates=(),
                            cohort_key=lambda name=None: name or "registered")
    monkeypatch.setattr(suites, "load", lambda name: suite)
    monkeypatch.setattr(sys, "argv", ["campaign", "--suite", "custom", "--execute"])
    campaign.main()
    assert planned[-1] == executed[-1] == "registered"
