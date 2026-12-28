"""Regression checks for the release, evidence and reporting boundaries."""

import csv
import json
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest


def test_flat_reference_preserves_direction_and_missing_values():
    from decisionlift.results.answer_profile import _scaled_cells

    data = pd.DataFrame({"flat": [3., 3., 2., 4., np.nan], "varying": [1., 3., 0., 4., np.nan]})
    for higher, expected in [(True, [50, 50, 0, 100]), (False, [50, 50, 100, 0])]:
        scaled = _scaled_cells(data, [0, 1], higher)
        assert scaled.flat.iloc[:4].tolist() == expected
        assert scaled.iloc[-1].isna().all()


def test_preserve_arbitrarily_named_accepted_reports(tmp_path):
    from decisionlift.platform.vsc.maintenance import evidence_names

    (tmp_path / "resolution.json").write_text(json.dumps({
        "accepted": True, "stage": "resolution", "reviewed_by": "owner",
        "evidence": [{"path": "old\\report.json", "sha256": "a" * 64}],
    }))
    (tmp_path / "list.json").write_text("[]")
    assert evidence_names(tmp_path) == {"resolution.json", "report.json", "a" * 64 + ".json"}


def test_repacked_equivalent_sqlite_and_real_changes(tmp_path):
    from decisionlift.platform.vsc.publication import equivalent_snapshots

    left, right = tmp_path / "a.db", tmp_path / "b.db"
    for size, name in [(4096, left), (8192, right)]:
        with closing(sqlite3.connect(name)) as db:
            db.execute(f"PRAGMA page_size={size}")
            db.executescript("CREATE TABLE t(v); INSERT INTO t VALUES (1), (NULL), (X'41');")
    assert left.read_bytes() != right.read_bytes()
    assert equivalent_snapshots(left, right)
    with closing(sqlite3.connect(right)) as db:
        db.execute("UPDATE t SET v=1.0 WHERE v=1")
        db.commit()
    assert not equivalent_snapshots(left, right)


def test_failed_download_rolls_back_changed_and_new_records(tmp_path, monkeypatch):
    from decisionlift.results import fetch, store, summaries
    from tests.test_score_batches import sample

    root, bundle = tmp_path / "tree", tmp_path / "download"
    previous, addition = sample("old"), sample("new")
    store.write_record(previous, root)
    old = store.record_bytes(previous.path(root))
    for item in (previous, addition):
        dst = bundle / "records" / item.path(root).relative_to(root / item.suite)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(json.dumps(item.to_dict()).encode())
    (bundle / "summaries").mkdir()
    (bundle / "summaries/x.csv").write_text("new")

    def fail(*args):
        assert store.record_bytes(previous.path(root)) != old
        assert store.record_bytes(addition.path(root))
        raise PermissionError("locked table")

    monkeypatch.setattr(summaries, "publish_tables", fail)
    with pytest.raises(PermissionError, match="locked table"):
        fetch.install(bundle, previous.suite, root, force=True)
    assert store.record_bytes(previous.path(root)) == old
    with pytest.raises(FileNotFoundError):
        store.record_bytes(addition.path(root))


def test_formula_safe_identity_roundtrip():
    from decisionlift.results import hub_catalogue as c

    sources = {"datasets": [{"id": "test", "source": "experiment", "revision": "-v1"}]}
    data = c._csv([dict(dataset="test", study_input="experiment", revision="-v1", terms="x",
                        scope="input", finding="linked", checked="2026-12-18")])
    assert b"'-v1" in data
    assert "test" in c.source_reviews(csv.DictReader(data.decode().splitlines()), sources)


def test_missing_or_stale_interval_evidence_is_visible(tmp_path, monkeypatch):
    from study import dataset_intervals as intervals

    monkeypatch.setattr(intervals, "datasets", lambda *args: (["missing", "stale"], "export"))
    monkeypatch.setattr(intervals, "output_dir", lambda *args: tmp_path)
    (tmp_path / "stale.json").write_text('{"complete": true, "export_sha256":"old"}')
    with pytest.raises(ValueError, match="missing, stale"):
        intervals.verified_intervals("A1", {"sha256": "export"})


def test_worker_echo_cannot_hide_ambiguous_dispatch():
    from decisionlift.features.extraction.extraction import _DispatchStop

    for order in (["ambiguous", "account_stopped"], ["account_stopped", "ambiguous", "account_stopped"]):
        stop = _DispatchStop()
        for value in order:
            stop.set(value)
        assert stop.cause == "ambiguous"
        assert stop.reason() == "account_stopped"


def test_interval_collection_separates_plans_and_replaces_stale_csv(tmp_path, monkeypatch):
    from study import dataset_intervals as intervals

    monkeypatch.setattr(intervals, "datasets", lambda *args: (["one", "two"], "export"))
    monkeypatch.setattr(intervals, "output_dir", lambda *args: tmp_path)
    default = intervals.rules.RESAMPLES, intervals.rules.SEED

    def save(name, resamples, seed, *, rows=1, **overrides):
        row = dict(experiment="A3", dataset=name, resamples=resamples, seed=seed, provider="p",
                   kind="comparison", arm="a", feature_set="f", metric="m", value=0.1)
        body = dict(row, rules_version=intervals.rules.VERSION, cohort=intervals.COHORT, complete=True,
                    identity=intervals.identity("A3", name, "export", resamples, seed),
                    export_sha256="export", checks=[{"equal": True}], rows=[row] * rows)
        (tmp_path / f"{name}.json").write_text(json.dumps(body | overrides), encoding="utf-8")

    save("one", *default)
    save("two", 200, 3)
    current = intervals.collect("A3")
    assert current.dataset.tolist() == ["one"] and current.attrs["missing_datasets"] == ["two"]
    with pytest.raises(ValueError, match="stale"):
        intervals.verified_intervals("A3", {"sha256": "export"})
    alternate = intervals.collect("A3", resamples=200, seed=3)
    assert alternate.dataset.tolist() == ["two"]
    assert pd.read_csv(tmp_path / "dataset_intervals.csv").dataset.tolist() == ["two"]
    save("two", *default)
    pd.testing.assert_frame_equal(intervals.collect("A3"), intervals.verified_intervals("A3", {"sha256": "export"}))
    save("two", *default, checks=[{"equal": False}])
    with pytest.raises(ValueError, match="Inconsistent"):
        intervals.collect("A3")
    save("two", *default, rows=2)
    with pytest.raises(ValueError, match="Duplicate"):
        intervals.collect("A3")
    monkeypatch.setattr(intervals, "datasets", lambda *args: (["one", "two"], "new-export"))
    assert intervals.collect("A3").empty
    csv_result = pd.read_csv(tmp_path / "dataset_intervals.csv")
    assert csv_result.empty and list(csv_result) == intervals.COLUMNS
