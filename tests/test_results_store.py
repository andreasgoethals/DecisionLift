"""Score-record store: merging, refusal and superseding (including reruns at a new commit)."""

from __future__ import annotations

import dataclasses
import json

import pytest

from decisionlift.results import schema as s
from decisionlift.results import store


def record(commit="b" * 40, roc_auc=0.91, arm="per_column", **changes) -> s.ScoreRecord:
    base = s.ScoreRecord(
        evaluation="B1", evaluation_version=1, suite="decisionlift-v1",
        component=s.Component(kind="decision", name="liquid", revision="a" * 40),
        dataset=s.DatasetRef(name="BIN_TEXT_FAKE_JOB_POSTING", revision="version 1"),
        configurations=(s.Configuration(arm=arm, predictor="catboost", feature_set=None, status="ok",
                                        metrics={"roc_auc": roc_auc}),),
        cost=s.Cost(), provenance=s.Provenance(commit=commit, versions={"B1": 1}, created="2026-12-04T10:00:00Z",
                                               dirty=False, origin="native"))
    return dataclasses.replace(base, **changes)


def test_record_table_uses_the_logical_record_hash(tmp_path):
    from decisionlift.results import score_batches, summaries

    before, after = tmp_path / "original", tmp_path / "migrated"
    item = record()
    path, _ = store.write_record(item, before)
    assert score_batches.migrate(item.suite, before, after) == 1
    (logical, saved), = store.iter_records(item.suite, after)
    assert not logical.exists()
    table = summaries.record_table([(logical, saved)])
    assert table.sha256.tolist() == [store.record_sha256(path)]


def test_same_commit_records_merge_and_identical_records_are_unchanged(tmp_path):
    assert store.write_record(record(), tmp_path)[1] == "written"
    assert store.write_record(record(), tmp_path)[1] == "unchanged"
    path, status = store.write_record(record(arm="joint"), tmp_path)
    assert status == "merged"
    assert [c.arm for c in s.ScoreRecord.read(path).configurations] == ["per_column", "joint"]


def test_a_rerun_at_a_new_commit_needs_supersede_and_moves_the_old_record(tmp_path):
    path, _ = store.write_record(record(), tmp_path)
    rerun = record(commit="c" * 40, roc_auc=0.92)
    with pytest.raises(s.MergeError, match="--supersede"):
        store.write_record(rerun, tmp_path)
    assert s.ScoreRecord.read(path) == record()
    assert store.write_record(rerun, tmp_path, supersede=True, dry_run=True)[1] == "superseded"
    assert s.ScoreRecord.read(path) == record()
    assert store.write_record(rerun, tmp_path, supersede=True) == (path, "superseded")
    assert s.ScoreRecord.read(path) == rerun
    moved = list((tmp_path / "decisionlift-v1" / "superseded").rglob("*.json"))
    assert len(moved) == 1 and s.ScoreRecord.read(moved[0]) == record()
    assert moved[0] == store.superseded_path(record(), tmp_path)


def test_conflicting_content_at_the_same_commit_is_refused_unless_superseded(tmp_path):
    store.write_record(record(), tmp_path)
    with pytest.raises(s.MergeError, match="Conflicting results"):
        store.write_record(record(roc_auc=0.5), tmp_path)
    store.write_record(record(roc_auc=0.5), tmp_path, supersede=True)
    assert s.ScoreRecord.read(record().path(tmp_path)).configurations[0].metrics["roc_auc"] == 0.5


def test_unarchived_replacement_leaves_no_superseded_copy(tmp_path):
    store.write_record(record(), tmp_path)
    store.write_record(record(commit="c" * 40), tmp_path, supersede=True, archive=False)
    assert not (tmp_path / "decisionlift-v1" / "superseded").exists()


def test_locks_stay_outside_the_suite_bundle(tmp_path):
    store.write_record(record(), tmp_path)
    locks = [p for p in tmp_path.rglob("*.lock")]
    assert locks and all(p.parent == tmp_path / ".locks" for p in locks)


def test_origin_is_validated_and_must_agree_for_a_merge():
    body = record().to_dict()
    assert body["provenance"]["origin"] == "native"
    body["provenance"]["origin"] = "copied"
    with pytest.raises(s.SchemaError, match="origin"):
        s.validate(body)
    historical = record(provenance=dataclasses.replace(record().provenance, origin="historical_conversion"))
    with pytest.raises(s.MergeError, match="historical"):
        record().merge(dataclasses.replace(historical, configurations=(
            dataclasses.replace(historical.configurations[0], arm="joint"),)))
    assert "origin" not in json.dumps(record(provenance=dataclasses.replace(record().provenance, origin=None)).to_dict())


@pytest.mark.parametrize("metric, value", [("roc_auc", 1.2), ("r2", 1.5), ("ece", -0.1), ("spearman", 1.01),
                                           ("meaning_following_rate", 1.5)])
def test_declared_metric_ranges_are_enforced(metric, value):
    body = record().to_dict()
    body["configurations"][0]["metrics"] = {metric: value}
    with pytest.raises(s.SchemaError, match=metric):
        s.validate(body)


def test_unlisted_metrics_and_ratio_form_may_be_negative():
    body = record().to_dict()
    body["configurations"][0]["metrics"] = {"meaning_following_ratio": -6.0, "measured": 500, "r2": -3.0}
    s.validate(body)
