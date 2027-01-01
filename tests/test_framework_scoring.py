"""Cross the public prediction, verification, reporting and storage boundaries."""
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from decisionlift.results import artifacts, headline, scoring, store
from decisionlift.results.metrics import (
    headroom_eligible,
    headroom_share,
    near_ceiling,
    range_problem,
)


def test_unbounded_metrics_still_require_finite_observations():
    for metric, value in (("r2", -np.inf), ("log_loss", np.inf), ("custom", np.nan)):
        assert "finite" in range_problem(metric, value)
    assert range_problem("r2", -14.96) is None
    assert range_problem("r2", None) is None


def test_headroom_boundary_and_common_predictor_panel():
    baselines = np.array([-.5, .98, .981, .999, np.nextafter(1., 0.), 1., 1.1, np.nan])
    np.testing.assert_allclose(headroom_share([.25, .99, .995, .99, 1, .9, .8, .7], baselines),
                               [.5, .5, .014 / .019, -9., 1., np.nan, np.nan, np.nan], equal_nan=True)
    np.testing.assert_array_equal(headroom_eligible(baselines), [True] * 5 + [False] * 3)
    np.testing.assert_array_equal(near_ceiling(baselines), [False] * 5 + [True, True, False])
    data = pd.DataFrame([("m", "a", "p", .2), ("m", "a", "q", .4), ("m", "b", "p", .8)],
                        columns=["component", "dataset", "predictor", "gain"])
    out = headline.primary_utility(data, ["p", "q"], {"resamples": 10, "seed": 7})
    assert out.iloc[0].datasets == 1
    assert out.iloc[0].utility == pytest.approx(.3)


@pytest.mark.parametrize("classes,values", [(["yes", "no"], ["no", "yes"] * 4),
                                           (["z", "a", "m"], ["a", "m", "z"] * 3)])
def test_scores_follow_class_identity(classes, values):
    ids = list(map(str, range(len(values))))
    frame = pd.DataFrame({"row_id": ids, **{f"p_c{i:03d}": [float(x == c) for x in values]
                                            for i, c in enumerate(classes)}})
    task = "binary_classification" if len(classes) == 2 else "multiclass_classification"
    meta = {"task_type": task, "class_order": classes, "positive_class": classes[0]}
    assert scoring.score(frame, pd.Series(values, index=ids).iloc[::-1], meta) == 1


@pytest.mark.parametrize("packed", [False, True])
def test_concurrent_publication_resume_and_fail_closed_scoring(tmp_path, packed, capsys):
    root, records = tmp_path / "pred", tmp_path / "scores"
    ids = [f"csv:{i}" for i in range(10)]
    labels = pd.Series(np.arange(10.), index=ids)
    partitions = {i: set(ids[2*i:2*i+2]) for i in range(5)}
    meta = dict(evaluation="B1", component="toy", component_kind="decision", dataset="example",
                arm="decision", predictor="linear", task_type="regression")
    def publish(i, **kwargs):
        frame = pd.DataFrame({"row_id": ids[2*i:2*i+2], "prediction": [float(2*i), float(2*i+1)]})
        provenance = {"component_revision": "v1", "dataset_revision": "v1", "evaluation_version": 1,
                      **kwargs.pop("extra", {})}
        return artifacts.write_predictions(root, frame, fold=i, **meta, extra=provenance, packed=packed, **kwargs)
    def score(folds=partitions):
        return scoring.score_artifacts(root, suite="toy", evaluation="B1", evaluation_version=1,
                                       revisions={"toy": "v1"}, dataset_revisions={"example": "v1"},
                                       labels=lambda _: labels, test_folds=lambda _: folds)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(publish, range(4)))
    with pytest.raises(ValueError, match="every prescribed outer fold"):
        score()
    path = publish(4)
    publish(4, exist_ok=True)
    with pytest.raises(FileExistsError):
        publish(4, exist_ok=True, extra={"split": "different"})
    folded = dict(partitions)
    folded[0], folded[1] = folded[1], folded[0]
    with pytest.raises(ValueError, match="prespecified"):
        score(folded)
    row, = score()
    problems = scoring.recompute(row, root, labels=lambda _: labels, test_folds=lambda _: partitions)
    assert not problems
    # Fold checks use the selected store even if the score's own copy of the digest is wrong.
    hashes = dict(row.provenance.artifact_checksums)
    hashes[next(iter(hashes))] = "e" * 64
    bad_provenance = replace(row, provenance=replace(row.provenance, artifact_checksums=hashes))
    problems = scoring.recompute(bad_provenance, root, labels=lambda _: labels, test_folds=lambda _: partitions)
    assert any("artifact checksum differs" in p for p in problems)
    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(lambda _: store.write_record(row, records)[1], range(2))) == ["unchanged", "written"]
    from decisionlift import cli

    plan = cli.reexecution_plan(records, "toy", "toy", root)
    assert type(plan["seed"]) is int and plan["request_ids"]
    assert cli.reexecution_plan(records, "toy", "toy", root, seed=plan["seed"]) == plan
    args = SimpleNamespace(path=None, root=records, suite="toy", component="toy", reexecute=False,
                           plan_reexecution=True, artifacts=root, seed=plan["seed"])
    capsys.readouterr()
    assert cli._verify(args) == 0
    assert json.loads(capsys.readouterr().out) == plan
    args.artifacts = tmp_path / "missing"
    assert cli._verify(args) == 2
    missing = json.loads(capsys.readouterr().out)
    assert missing["plan"]["status"] == "missing_prediction_artifact"
    assert missing["plan"]["seed"] == plan["seed"]
    args.component = "absent"
    assert cli._verify(args) == 2
    assert json.loads(capsys.readouterr().out)["plan"]["status"] == "no_prediction_artifacts"

    def missing_raw(dataset):
        raise FileNotFoundError(dataset)
    assert "cannot load labels" in scoring.recompute(row, root, labels=missing_raw)[0]
    cfg = row.configurations[0]
    bad = replace(row, configurations=(replace(cfg, metrics={**cfg.metrics, "r2": 0.1}),))
    assert scoring.recompute(bad, root, labels=lambda _: labels, test_folds=lambda _: partitions)
    exported = tmp_path / "standalone"
    cell = dict(evaluation="B1", component="toy", dataset="example")
    folder = artifacts.export_prediction_cell(root, exported, **cell)
    with pytest.raises(FileExistsError):
        artifacts.export_prediction_cell(root, exported, **cell)
    assert len(artifacts.prediction_files(folder)) == 5
    assert not artifacts.verify_manifest(folder / "decision" / "linear")
    assert not scoring.recompute(row, exported, labels=lambda _: labels, test_folds=lambda _: partitions)
    _check_prediction_exchange(tmp_path, records, root, row, labels, partitions)
    if packed:
        assert not path.parent.exists()
        with closing(sqlite3.connect(path.parents[2] / "predictions.sqlite3")) as db, db:
            db.execute("UPDATE folds SET parquet=? WHERE member LIKE '%fold_4.parquet'", (b"damaged",))
    else:
        path.write_bytes(b"damaged fixture")
    assert scoring.recompute(row, root, labels=lambda _: labels, test_folds=lambda _: partitions)


def _check_prediction_exchange(tmp_path, records, root, record, labels, partitions):
    import shutil

    from decisionlift import cli
    from decisionlift.results import fetch

    base = store.suite_root("toy", records)
    summaries = store.summaries_dir("toy", records)
    summaries.mkdir(parents=True)
    (summaries / "sources.json").write_text(json.dumps({"record_sha256": {
        record.path(records).relative_to(base).as_posix(): store.record_sha256(record.path(records))}}))
    artifacts.write_manifest(summaries)
    published = base / "artifacts" / "predictions"
    shutil.copytree(root, published)
    (published / "unpublished.txt").write_text("private")
    bundle = fetch.stage("toy", records, tmp_path / "out", artifacts=True)
    assert fetch.bundle_problems(bundle, artifacts=True) == []
    assert not list(bundle.rglob("unpublished.txt"))
    downloaded = tmp_path / "local"
    fetch.install(bundle, "toy", downloaded)
    assert cli.reexecution_plan(downloaded, "toy", "toy", None, seed=4)["request_ids"]
    assert not scoring.recompute(record, store.installed_predictions("toy", downloaded, "B1"),
                                 labels=lambda _: labels, test_folds=lambda _: partitions)
    db, = bundle.rglob("predictions.sqlite3")
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("INSERT INTO folds SELECT 'unlisted/linear/fold_0.parquet', sha256, parquet FROM folds LIMIT 1")
    assert "unreferenced" in fetch.bundle_problems(bundle, artifacts=True)[0]
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DELETE FROM folds WHERE member LIKE 'unlisted/%'")
        conn.execute("UPDATE folds SET parquet=?", (b"tamper",))
    assert "checksum" in fetch.bundle_problems(bundle, artifacts=True)[0]
    db.unlink()
    assert "missing" in fetch.bundle_problems(bundle, artifacts=True)[0]
    assert fetch.bundle_problems(bundle, artifacts=False) == []


def test_extra_artifact_columns_are_refused():
    frame = pd.DataFrame({"row_id": ["1"], "prediction": [1.], "actual_target": [1.]})
    with pytest.raises(ValueError, match="only the declared outputs"):
        artifacts.validate_frame(frame, "regression", [])

def test_incomplete_submission_does_not_rank_ahead_of_complete_panel():
    from decisionlift import suites

    cfg = dict(suites.load("decisionlift-v1").headline)
    cfg.update(expected_datasets=["one", "two"], strong_predictors={
        "rule": "top_k_structured_mean", "structured_arm": cfg["baseline_arm"], "candidates": ["p"], "k": 1})
    rows = []
    for d in cfg["expected_datasets"]:
        for component, kind, arm, value in [("p", "predictor", cfg["baseline_arm"], .7),
                                           ("complete", "decision", cfg["decision_arm"], .72),
                                           ("partial", "decision", cfg["decision_arm"], .9)]:
            if d == "two" and component == "partial":
                continue
            rows.append(("B1", kind, component, d, arm, "p", None, value))
    scores = pd.DataFrame(rows, columns=headline.SCORE_COLUMNS)
    table, context = headline.leaderboard(scores, cfg)
    assert set(context["matrix"].component) == {"complete"}
    board = table.set_index("component")
    assert board.loc["complete", "coverage_status"] == "complete"
    assert np.isfinite(board.loc["complete", "utility"])
    assert np.isnan(board.loc["partial", "utility"])
    assert np.isfinite(board.loc["partial", "observed_utility"])


def test_installed_evidence_mirror_is_verified_and_cannot_mask_changed_original(tmp_path, monkeypatch):
    from decisionlift import cli
    from decisionlift.core.utils import paths

    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(paths, "on_cluster", lambda: False)
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    original = tmp_path / "pilot.json"
    original.write_bytes(b"bounded hosted pilot")
    checksum = artifacts.sha256_file(original)
    record = SimpleNamespace(provenance=SimpleNamespace(artifact_checksums={"pilot.json": checksum}))
    original.rename(mirror / checksum)

    def verify():
        return cli._checksum_problems(record, {}, required=True, evidence=mirror)

    assert verify() == ([], 1)
    original.write_bytes(b"changed")
    assert "checksum differs" in verify()[0][0]
    original.unlink()
    (mirror / checksum).write_bytes(b"damaged mirror")
    assert "checksum differs" in verify()[0][0]


def test_frozen_native_checkout_uses_campaign_data_for_compact_receipts(tmp_path, monkeypatch):
    from decisionlift import cli
    from decisionlift.core.utils import paths

    release = tmp_path / "source" / ("a" * 40)
    data = tmp_path / "data" / "DecisionLift" / "output"
    durable = tmp_path / "project" / "DecisionLift"
    monkeypatch.setattr(paths, "on_cluster", lambda: True)
    monkeypatch.setattr(paths, "REPO_ROOT", release)
    monkeypatch.setattr(paths, "outputs_dir", lambda: data)
    monkeypatch.setattr(paths, "durable_project_override", lambda: durable)
    name = "output/general/0/manifests/accepted.json"
    files = [root / name for root in (data.parent, durable, release)]
    for path in files:
        path.parent.mkdir(parents=True)
    receipt, bulk, stale = files
    receipt.write_bytes(b"accepted evidence")
    bulk.write_bytes(receipt.read_bytes())
    stale.write_bytes(b"old execution copy")
    record = SimpleNamespace(provenance=SimpleNamespace(artifact_checksums={name: artifacts.sha256_file(receipt)}))
    assert cli._checksum_problems(record, {}, required=True) == ([], 1)
    receipt.write_bytes(b"changed")
    assert "checksum differs" in cli._checksum_problems(record, {}, required=True)[0][0]
    receipt.unlink()
    assert cli._checksum_problems(record, {}, required=True) == ([], 1)
    bulk.unlink()
    assert "unavailable" in cli._checksum_problems(record, {}, required=True)[0][0]


@pytest.mark.skipif(os.name != "nt", reason="Windows extended path prefix")
def test_export_resolves_again_if_another_writer_creates_a_parent(tmp_path, monkeypatch):
    folder = tmp_path / "new" / "block"
    resolve = Path.resolve
    raced = False

    def during_publication(path, *args, **kwargs):
        nonlocal raced
        if path == folder and not raced:
            raced = True
            path.parent.mkdir()
            # Simulate the extended prefix that Windows can retain when a
            # path-not-found becomes file-not-found during Path.resolve().
            return Path("\\\\?\\" + str(path))
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", during_publication)
    assert artifacts.relative_member(tmp_path, "new/block") == folder
    assert raced


def test_export_rejects_a_persistent_path_outside_the_root(tmp_path, monkeypatch):
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    resolve = Path.resolve

    def redirected(path, *args, **kwargs):
        return outside if path == root / "member" else resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", redirected)
    with pytest.raises(ValueError, match="leaves its root"):
        artifacts.relative_member(root, "member")


def test_response_export_checks_source_atomically_and_preserves_existing_artifacts(tmp_path):
    source, output = tmp_path / "store.sqlite3", tmp_path / "public"
    block = pd.DataFrame({"row_id": ["r0"], "p": [0.2]}).to_parquet(index=False)
    links = pd.DataFrame({"row_id": ["r0"], "request_key": ["key"]}).to_parquet(index=False)
    artifact = "c" * 64
    identity = {"artifact_id": artifact, "identity": {"provider": "p", "dataset_id": "d", "representation": "joint"},
                "sha256": {name: artifacts.sha256_bytes(data) for name, data in
                           (("features.parquet", block), ("requests.parquet", links))}}
    with closing(sqlite3.connect(source)) as db, db:
        db.execute("CREATE TABLE feature_artifacts (artifact_id TEXT, manifest_json TEXT, "
                   "features_parquet BLOB, requests_parquet BLOB)")
        db.execute("INSERT INTO feature_artifacts VALUES (?, ?, ?, ?)", (artifact, json.dumps(identity), block, links))

    with ThreadPoolExecutor(2) as pool:
        a, b = list(pool.map(lambda _: artifacts.export_responses(source, output), range(2)))
    assert a == b
    folder = output / "p" / "d" / ("joint__" + artifact[:16])
    assert artifacts.verify_manifest(folder) == []
    with closing(sqlite3.connect(source)) as db, db:
        db.execute("UPDATE feature_artifacts SET features_parquet=?", (links,))
    with pytest.raises(ValueError, match="Source checksum"):
        artifacts.export_responses(source, output)
    assert (folder / "features.parquet").read_bytes() == block
    with closing(sqlite3.connect(source)) as db, db:
        db.execute("UPDATE feature_artifacts SET features_parquet=?", (block,))
    (folder / "features.parquet").write_bytes(b"damaged destination")
    with pytest.raises(FileExistsError, match="incomplete response"):
        artifacts.export_responses(source, output)
    assert (folder / "features.parquet").read_bytes() == b"damaged destination"


def test_reference_gain_counts_its_datasets_and_needs_a_complete_panel():
    reference = {"evaluation": "B2", "arm": "frozen"}
    scores = pd.DataFrame([("B2", "predictor", "p", d, "frozen", "p", None, v)
                           for d, v in (("one", .70), ("two", .80), ("three", .99), ("four", 1.))],
                          columns=headline.SCORE_COLUMNS)
    gains = pd.DataFrame([("m", "p", d, v) for d, v in (("one", .76), ("two", .84), ("three", .995), ("four", .97))],
                         columns=["component", "predictor", "dataset", "score"])
    expected = ["one", "two", "three", "four"]
    table = headline.reference_gain(scores, gains, ["p"], reference, expected, counts=True)
    assert table.loc["m", "datasets"] == 3 and table.loc["m", "near_ceiling_datasets"] == 1
    assert table.loc["m", "gain"] == pytest.approx(np.mean([.06 / .30, .04 / .20, .005 / .01]))
    assert headline.reference_gain(scores, gains, ["p"], reference, expected)["m"] == table.loc["m", "gain"]
    # A decision score missing on an expected dataset leaves no value, never a partial mean.
    partial = headline.reference_gain(scores, gains[gains.dataset != "two"], ["p"], reference, expected)
    assert "m" not in partial


def _identity_fixture(root, *, checkpoints, dirty=(False,) * 5, arm="decision", packed=False):
    ids = [f"csv:{i}" for i in range(10)]
    labels = pd.Series(np.arange(10.), index=ids)
    partitions = {i: set(ids[2*i:2*i+2]) for i in range(5)}
    for i in range(5):
        frame = pd.DataFrame({"row_id": ids[2*i:2*i+2], "prediction": [float(2*i), float(2*i+1)]})
        extra = {"component_revision": "v1", "dataset_revision": "v1", "evaluation_version": 1,
                 "split_id": "split", "predictor_checkpoint": checkpoints[i],
                 "execution": {"producer_commit": "c", "producer_dirty": dirty[i]}}
        artifacts.write_predictions(root, frame, fold=i, evaluation="B1", component="toy", component_kind="decision",
                                    dataset="example", arm=arm, predictor="linear", task_type="regression",
                                    extra=extra, packed=packed)

    def score(source=root):
        return scoring.score_artifacts(source, suite="toy", evaluation="B1", evaluation_version=1,
                                       revisions={"toy": "v1"}, dataset_revisions={"example": "v1"},
                                       labels=lambda _: labels, test_folds=lambda _: partitions)
    return score, labels, partitions


@pytest.mark.parametrize("outcome", ["retry", "occupied", "blocked"])
def test_prediction_export_handles_sharing_conflicts(tmp_path, monkeypatch, outcome):
    from decisionlift.core.utils import files

    root, dest = tmp_path / "packed", tmp_path / "export"
    _identity_fixture(root, checkpoints=["a"] * 5, packed=True)
    cell = dict(evaluation="B1", component="toy", dataset="example")
    target = artifacts.prediction_cell(dest, **cell)
    original = os.rename
    attempts = []
    native_conflicts = 0

    def interrupted(source, destination, *args, **kwargs):
        nonlocal native_conflicts
        if Path(destination) == target:
            attempts.append(Path(source))
            if outcome == "occupied":
                target.mkdir()
                (target / "prior").write_bytes(b"keep")
            if outcome != "retry" or len(attempts) == 1:
                raise PermissionError("sharing violation")
            # Windows may also reject a real rename while a scanner holds the stage.
            try:
                return original(source, destination, *args, **kwargs)
            except PermissionError:
                native_conflicts += 1
                raise
        return original(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "rename", interrupted)
    if outcome != "retry":
        monkeypatch.setattr(files.time, "sleep", lambda _: None)
    if outcome == "occupied":
        with pytest.raises(FileExistsError):
            artifacts.export_prediction_cell(root, dest, **cell)
        assert len(attempts) == 1 and (target / "prior").read_bytes() == b"keep"
        assert not attempts[0].exists()
        return
    if outcome == "blocked":
        with pytest.raises(files.ReplacementBlocked):
            artifacts.export_prediction_cell(root, dest, **cell)
        assert not target.exists()
        published = attempts[-1]
    else:
        published = artifacts.export_prediction_cell(root, dest, **cell)
        assert len(attempts) == 2 + native_conflicts and published == target
        assert len(set(attempts)) == 1
        assert not attempts[0].exists()
    assert len(artifacts.prediction_files(published)) == 5
    assert not artifacts.verify_manifest(published / "decision" / "linear")


def test_scoring_and_recompute_read_each_fold_once_in_both_layouts(tmp_path, monkeypatch):
    from decisionlift.results import packed_predictions

    packed, loose = tmp_path / "packed", tmp_path / "loose"
    score, labels, folds = _identity_fixture(packed, checkpoints=["a"] * 5, packed=True)
    artifacts.export_prediction_cell(packed, loose, evaluation="B1", component="toy", dataset="example")
    checksums = {path.relative_to(loose).as_posix(): artifacts.sha256_file(path)
                 for path in artifacts.prediction_files(loose)}
    reads = []
    get, read_bytes = packed_predictions.get_with_checksum, Path.read_bytes

    def count_packed(path, **kwargs):
        entry = get(path, **kwargs)
        if entry is not None:
            reads.append(path)
        return entry

    def count_loose(path):
        if path.suffix == ".parquet":
            reads.append(path)
        return read_bytes(path)

    monkeypatch.setattr(packed_predictions, "get_with_checksum", count_packed)
    monkeypatch.setattr(Path, "read_bytes", count_loose)
    records = []
    for root in (packed, loose):
        expected = sorted(root / name for name in checksums)
        reads.clear()
        record, = score(root)
        assert sorted(reads) == expected
        assert record.provenance.artifact_checksums == checksums
        records.append(record.write(tmp_path / "scores" / root.name).read_bytes())
        reads.clear()
        assert not scoring.recompute(record, root, labels=lambda _: labels, test_folds=lambda _: folds)
        assert sorted(reads) == expected
    assert records[0] == records[1]


@pytest.mark.parametrize("damage", ["fold", "provenance"])
def test_recompute_checks_both_digests_before_parquet_decode(tmp_path, monkeypatch, damage):
    import pyarrow.parquet as pq

    score, labels, folds = _identity_fixture(tmp_path, checkpoints=["a"] * 5)
    record, = score()
    first = record.configurations[0].per_fold[0]
    if damage == "fold":
        first["sha256"] = "0" * 64
    else:
        del record.provenance.artifact_checksums[first["artifact"]]
    monkeypatch.setattr(pq, "ParquetFile", lambda *_: pytest.fail("Decoded an unverified fold"))
    problems = scoring.recompute(record, tmp_path, labels=lambda _: labels, test_folds=lambda _: folds)
    assert "artifact checksum differs" in problems[0]


def test_a_partial_rerun_with_other_predictor_settings_is_not_a_complete_score(tmp_path):
    score, _, _ = _identity_fixture(tmp_path, checkpoints=["a", "a", "a", "b", "b"])
    with pytest.raises(ValueError, match="mix split or predictor-checkpoint"):
        score()


def test_predictions_from_uncommitted_source_are_not_scored(tmp_path):
    score, labels, partitions = _identity_fixture(tmp_path, checkpoints=["a"] * 5,
                                                  dirty=(False, False, True, False, False))
    with pytest.raises(ValueError, match="producer_dirty"):
        score()


def test_recompute_checks_the_recorded_comparison_identity(tmp_path):
    score, labels, partitions = _identity_fixture(tmp_path, checkpoints=["a"] * 5)
    row, = score()
    folds = row.configurations[0].per_fold
    assert {(f["split_id"], f["predictor_checkpoint"]) for f in folds} == {("split", "a")}
    assert not scoring.recompute(row, tmp_path, labels=lambda _: labels, test_folds=lambda _: partitions)
    changed = [{**f, "predictor_checkpoint": "b"} if f["fold"] == 4 else f for f in folds]
    bad = replace(row, configurations=(replace(row.configurations[0], per_fold=changed),))
    problems = scoring.recompute(bad, tmp_path, labels=lambda _: labels, test_folds=lambda _: partitions)
    assert problems and "predictor checkpoint differs" in problems[0]


def test_headline_refuses_a_baseline_with_another_predictor_checkpoint(tmp_path):
    from decisionlift import suites

    cfg = dict(suites.load("decisionlift-v1").headline)
    base_score, _, _ = _identity_fixture(tmp_path / "base", checkpoints=["old"] * 5, arm=cfg["baseline_arm"])
    arm_score, _, _ = _identity_fixture(tmp_path / "arm", checkpoints=["new"] * 5, arm=cfg["decision_arm"])
    base, = base_score()
    base = replace(base, component=replace(base.component, kind="predictor", name="linear"))
    decision, = arm_score()
    scores = headline.headline_scores([base, decision], {"example": "regression"})
    assert set(scores.comparison) == {"predictor_checkpoint=old|split_id=split",
                                      "predictor_checkpoint=new|split_id=split"}
    with pytest.raises(ValueError, match="predictor-checkpoint identity"):
        headline.paired_gains(scores, cfg)
    same = scores.assign(comparison="predictor_checkpoint=new|split_id=split")
    assert len(headline.paired_gains(same, cfg)) == 1
