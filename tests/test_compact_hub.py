"""The Hub mirror must restore the same result bytes as a checkout."""
from __future__ import annotations

import fnmatch
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow.parquet as pq
import pytest

from decisionlift import suites
from decisionlift.results import (
    artifacts,
    compact,
    distribution,
    fetch,
    hub_layout,
    hub_tables,
    store,
)


def test_upstream_seconds_conversion_preserves_missing_times():
    frame = pd.DataFrame({"timestamp": pd.to_datetime(["2000-01-01", None])})
    ref = dict(rows=2, study_dtypes=["object"], seconds_as_nanoseconds=["timestamp"])
    expected = pd.DataFrame({"timestamp": pd.Series(["1970-01-01 00:00:00.946684800", None], dtype=object)})
    ref["study_frame_sha256"] = hub_tables.frame_fingerprint(expected)
    restored = hub_tables._restore(frame, ref)
    assert pd.Timestamp(restored.timestamp[0]).value == 946684800
    assert pd.isna(restored.timestamp[1])


@pytest.fixture
def mirror(disposable_tree, monkeypatch):
    suite = suites.load()
    origin = store.suite_root(suite.name, store.default_root())
    bundle = disposable_tree / "input" / suite.name
    tables = shutil.copytree(origin / "summaries", bundle / "summaries")
    meta = tables / "sources.json"
    sources = json.loads(meta.read_bytes())
    # Exercise both suite-wide and dataset-level records without downloading the full benchmark.
    names = [next(name for name in sources["record_sha256"] if name.endswith("_all.json") == flag)
             for flag in (True, False)]
    sources.update(records=len(names), record_sha256={k: sources["record_sha256"][k] for k in names})
    meta.write_text(json.dumps(sources), encoding="utf-8")
    frame = pq.read_table(tables / "records.parquet").to_pandas()
    frame = frame.loc[frame.sha256.isin(sources["record_sha256"].values())]
    frame.to_csv(tables / "records.csv", index=False)
    frame.to_parquet(tables / "records.parquet", index=False)
    artifacts.write_manifest(tables)
    for name in names:
        target = bundle / "records" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(store.record_bytes(origin / name))
    release = distribution.release_snapshot(suite, bundle, responses=False)
    remote = disposable_tree / "hub"
    card = compact.pack(bundle, remote)
    assert "config_name: measurements" in card
    (remote / "release.json").write_text(json.dumps(release), encoding="utf-8")
    received = set()

    def download(*, repo_id, repo_type, revision, allow_patterns, local_dir):
        assert repo_type == "dataset" and revision == "a"*40
        received.clear()
        for path in remote.rglob("*"):
            key = path.relative_to(remote).as_posix()
            if path.is_file() and any(fnmatch.fnmatchcase(key, pattern) for pattern in allow_patterns):
                received.add(key)
                dest = Path(local_dir) / key
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
        return local_dir

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    return suite, remote, disposable_tree / "out", received, origin, names


@pytest.mark.parametrize("nested", [False, True])
def test_compact_round_trip_and_selective_download(mirror, nested):
    suite, remote, root, received, origin, names = mirror
    if nested:
        hub_layout.arrange(remote)
        assert {f.name for f in remote.iterdir()} == {"metadata", "results"}
    options = dict(repo="owner/toy", revision="a"*40)
    assert fetch.fetch_summaries(suite, root, **options) == len(compact.TABLE_FILES)
    assert not any(key.endswith(compact.MEASUREMENTS) for key in received)
    assert ("metadata/release.json" in received) == nested
    assert fetch.fetch(suite, root, **options) == len(compact.TABLE_FILES) + len(names)
    for name in names:
        assert store.record_bytes(root / suite.name / name) == store.record_bytes(origin / name)
    with pytest.raises(ValueError, match="No downloadable feature"):
        fetch.fetch_features(suite, root, component="lev", dataset="test", representation="joint", **options)


@pytest.mark.parametrize("damage", ["payload", "record_path", "missing", "release", "table"])
def test_compact_corruption_fails_before_install(mirror, damage):
    import pyarrow as pa

    suite, remote, root, *_ = mirror
    path = remote / compact.MEASUREMENTS
    table = pq.read_table(path)
    if damage == "missing":
        pq.write_table(table.slice(0, 1), path)
    elif damage == "release":
        release = remote / "release.json"
        release.write_text(json.dumps(dict(json.loads(release.read_bytes()), records=999)), encoding="utf-8")
    elif damage == "table":
        (remote / "cost.csv").write_bytes(b"bad")
    else:
        rows = table.to_pylist()
        rows[0].update({"record_json": "{}"} if damage == "payload" else {"dataset": "../elsewhere"})
        pq.write_table(pa.Table.from_pylist(rows), path)
    expected = {
        "payload": "changed measurement", "record_path": "Invalid score record path",
        "missing": "measurement schema or count", "release": "declared release",
        "table": "Summary verification failed",
    }
    with pytest.raises(ValueError, match=expected[damage]):
        fetch.fetch(suite, root, repo="owner/toy", revision="a"*40)
    assert not root.exists()


def test_upload_checks_bytes_against_snapshot(mirror):
    from decisionlift.results import publishing

    suite, remote, *_ = mirror
    (remote / "README.md").write_text("Results")
    digest = json.loads((remote / "release.json").read_bytes())["snapshot_sha256"]
    assert compact.MEASUREMENTS in publishing._dataset_files(remote, digest, suite)
    (remote / "leaderboard.csv").write_bytes(b"edited")
    with pytest.raises(ValueError, match="verification"):
        publishing._dataset_files(remote, digest, suite)


def test_inventory_checks_membership_and_digests(mirror):
    from decisionlift.results import summaries

    _, remote, *_ = mirror
    sources = json.loads((remote / "sources.json").read_bytes())
    table = pq.read_table(remote / "records.parquet").to_pandas()
    summaries.check_inventory(table, sources)
    table.loc[0, "sha256"] = "0"*64
    with pytest.raises(ValueError, match="inventory"):
        summaries.check_inventory(table, sources)


@pytest.mark.parametrize("via_fetch", [True, False])
def test_summary_rollback_when_manifest_is_locked(tmp_path, monkeypatch, via_fetch):
    from decisionlift.core.utils import files
    from decisionlift.results import summaries

    stage, previous = tmp_path / "new/summaries", tmp_path / "old/toy/summaries"
    stage.mkdir(parents=True)
    previous.mkdir(parents=True)
    for name in ("scores.csv", "scores.parquet", artifacts.MANIFEST):
        (stage / name).write_bytes(b"new")
        (previous / name).write_bytes(b"old")
    original = files.atomic_replace

    def replace(src, dst):
        if dst.name == artifacts.MANIFEST:
            raise PermissionError("locked manifest")
        original(src, dst)

    monkeypatch.setattr(files, "atomic_replace", replace)
    with pytest.raises(PermissionError, match="locked"):
        if via_fetch:
            fetch.install(stage.parent, "toy", tmp_path / "old", force=True)
        else:
            summaries.publish_tables(stage, previous)
    assert all(path.read_bytes() == b"old" for path in previous.iterdir())

def test_layout_rejects_mixed_metadata_and_unreviewed_paths(mirror):
    from decisionlift.results import publishing

    suite, folder, *_ = mirror
    (folder / "README.md").write_text("DecisionLift", encoding="utf-8")
    sha = json.loads((folder / "release.json").read_bytes())["snapshot_sha256"]
    flat = publishing._dataset_files(folder, sha, suite)
    hub_layout.arrange(folder)
    staged = publishing._dataset_files(folder, sha, suite)
    assert staged == {hub_layout.PATHS.get(k, k): v for k, v in flat.items()}
    assert set(hub_layout.superseded(set(flat), staged)) == set(flat) - {"README.md"}
    with pytest.raises(ValueError, match="mix releases"):
        hub_layout.superseded(set(flat) | {"keep-me.txt"}, staged)
    with pytest.raises(ValueError, match="mix releases"):
        hub_layout.superseded(set(flat), {k: v for k, v in staged.items() if not k.endswith("cost.csv")})
    (folder / "sources.json").write_bytes(flat["sources.json"])
    with pytest.raises(ValueError, match="Mixed"):
        hub_layout.unpack_download(folder)
    with pytest.raises(ValueError, match="Mixed"):
        publishing._dataset_files(folder, sha, suite)


def test_public_directory_matches_release_and_excludes_private_paths(mirror):
    import csv

    from decisionlift.results import hub_card, hub_catalogue, publishing

    suite, folder, *_ = mirror
    snapshot = json.loads((folder / "release.json").read_bytes())
    summary = hub_card.guide(suite, folder, snapshot, repo="owner/test", space_link="", private_assets=False)
    (folder / "README.md").write_text(summary, encoding="utf-8")
    hub_catalogue.write(suite, folder, private_assets=False)
    hub_layout.arrange(folder)
    assert "catalogue/results.csv" in summary and "catalogue/features.csv" not in summary
    assert "prepared/" not in summary
    review = publishing.stage_review(folder, snapshot["snapshot_sha256"], False, suite)
    staged = publishing._dataset_files(folder, review, suite)
    original = (folder / "README.md").read_bytes()
    (folder / "README.md").write_bytes(original + b"unreviewed")
    with pytest.raises(ValueError, match="approved review"):
        publishing._dataset_files(folder, review, suite)
    (folder / "README.md").write_bytes(original)
    assert "catalogue/features.csv" not in staged
    inventory = list(csv.DictReader(staged["catalogue/datasets.csv"].decode().splitlines()))
    assert [row["dataset"] for row in inventory] == list(suite.datasets)
    assert all(not row["table"] and not row["metadata"] for row in inventory)
    assert all(row["original_source"] and row["terms"] and row["checked"] for row in inventory)
    tables = list(csv.DictReader(staged["catalogue/results.csv"].decode().splitlines()))
    # Each internal table keeps its schema, including tables with no measurements yet.
    assert [row["table"] for row in tables] == [
        name for name in hub_catalogue.TABLES if pq.read_metadata(folder / hub_layout.PATHS[name + ".parquet"]).num_rows
    ]
    assert all(row["parquet"] in staged and (not row["csv"] or row["csv"] in staged) for row in tables)
    assert int(tables[-1]["rows"]) == snapshot["records"]
    from decisionlift.reporting import site
    from decisionlift.results import summaries

    root = folder.parent / "pinned"
    hub = fetch.report_source(suite, root, "a"*40)
    reviews = hub["source_reviews"]
    assert set(reviews) == set(suite.datasets)
    assert reviews["REG_TEXT_MERCARI_MARKETPLACE"]["finding"] == "restricted"
    assert sum(bool(row["intermediate_licence"]) for row in inventory) == 9
    assert "CC BY-NC-SA 4.0" in reviews["REG_TEXT_MERCARI_MARKETPLACE"]["scope"]
    built = site.build(summaries.load(suite.name, root), folder.parent / "site", hub=hub)
    assert "Competition-only terms" in built.read_text(encoding="utf-8")
    assert "/catalogue/datasets.csv" in built.with_name("README.md").read_text(encoding="utf-8")
    index = folder / "catalogue/datasets.csv"
    index.write_bytes(index.read_bytes().replace(b"CC0", b"unreviewed"))
    with pytest.raises(ValueError, match="catalogue differs"):
        publishing._dataset_files(folder, snapshot["snapshot_sha256"], suite)
    index.unlink()
    with pytest.raises(ValueError, match="Incomplete Hub catalogue"):
        publishing._dataset_files(folder, snapshot["snapshot_sha256"], suite)


def test_directory_rejects_mismatched_review_and_duplicate_archives(mirror):
    import csv

    from decisionlift.results import hub_catalogue, resources

    suite, folder, *_ = mirror
    sources = json.loads((folder / "sources.json").read_bytes())
    sources["datasets"][0]["revision"] = "different"
    with pytest.raises(ValueError, match="does not cover"):
        list(hub_catalogue.datasets(suite, sources, private_assets=False))
    dataset = next(iter(suite.datasets))
    path = resources.feature_path("lev", dataset, "joint")
    block = dict(component="lev", dataset=dataset, representation="joint", revision="123", rows=7)
    index = folder / "response-index.json"
    index.write_text(json.dumps({"artifacts": [block]}))
    (folder / resources.INDEX).write_text(json.dumps({"files": {path: "a"*64}}))
    directory = hub_catalogue.build(suite, folder, private_assets=True)
    records = list(csv.DictReader(directory["catalogue/features.csv"].decode().splitlines()))
    assert records == [dict(dataset=dataset, model="lev", revision="123", view="joint",
                            rows="7", path=path, sha256="a"*64)]
    index.write_text(json.dumps({"artifacts": [block, block]}))
    with pytest.raises(ValueError, match="Feature catalogue"):
        hub_catalogue.build(suite, folder, private_assets=True)


@pytest.mark.parametrize("suffix", ["", " · "])
def test_guide_separates_space_and_download_links(mirror, suffix):
    from decisionlift.results import hub_card

    suite, root, *_ = mirror
    snapshot = json.loads((root / "release.json").read_bytes())
    link = "[Explore](https://huggingface.co/spaces/owner/test)"
    guide = hub_card.guide(suite, root, snapshot, repo="owner/test", space_link=link + suffix, private_assets=False)
    assert link + " · [" in guide


def test_empty_summary_tables_keep_schemas_but_never_appear_as_downloads(mirror):
    from decisionlift.results import hub_card, hub_catalogue

    suite, root, *_ = mirror
    snapshot = json.loads((root / "release.json").read_bytes())
    for name in hub_catalogue.TABLES:
        file = root / f"{name}.parquet"
        empty = pq.read_table(file).slice(0, 0)
        pq.write_table(empty, file)
        assert pq.read_schema(file) == empty.schema
    guide = hub_card.guide(suite, root, snapshot, repo="owner/test", space_link="", private_assets=False)
    assert "leaderboard.csv" not in guide and "measurements.parquet" not in guide
    directory = hub_catalogue.build(suite, root, private_assets=False)
    assert directory["catalogue/results.csv"].decode().splitlines() == ["section,table,description,rows,parquet,csv"]
