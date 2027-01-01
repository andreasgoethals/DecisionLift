"""Private reuse, incomplete panels and independent summary reconstruction."""
import fnmatch
import json
import shutil
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from decisionlift import api
from decisionlift.core import registry
from decisionlift.core.metadata import LoadedDataset, TaskMetadata
from decisionlift.core.utils.serialization import digest
from decisionlift.results import artifacts, distribution, fetch, publishing, resources, store
from decisionlift.results.answer_profile import _relative


def test_reference_does_not_move_with_newcomers_or_missing_measurements():
    cells = pd.DataFrame([[2., 4.], [4., 4.], [99., 4.], [3., np.nan]], index=list("abcd"))
    assert _relative(cells, ["a", "b"], True).tolist()[:3] == [25., 75., 75.]
    assert _relative(cells, ["a", "b"], False).iloc[0] == 75
    assert np.isnan(_relative(cells, ["a", "b"], True).loc["d"])
    assert _relative(cells, ["a", "d"], True).isna().all()


def test_private_data_cannot_be_submitted_to_public_repo_or_another_owner():
    private = SimpleNamespace(hub=dict(dataset="owner/results", space="owner/demo"))
    for public in (False, True):
        with pytest.raises(ValueError, match="private personal"):
            publishing.publish(private, api=SimpleNamespace(whoami=lambda: dict(name="outsider")), build_site=None,
                               dataset_parent="a"*40, space_parent="b"*40, public=public, folder=Path("tmp"),
                               private_assets=True)


@pytest.fixture
def study(tmp_path, monkeypatch):
    folder = tmp_path / "hub"
    folder.mkdir()
    blocks = tmp_path / "stores"
    suite = SimpleNamespace(name="fixture", version=1, datasets=["sample"], hub={"dataset": "owner/toy"})
    task = TaskMetadata("sample", "Sample", "y", "regression", (), ("text",), ())
    frame = pd.DataFrame({"text": ["a", "b", np.nan, "a", "", "a", "e"], "y": np.arange(7)})
    source = dict(data_identity="e"*64, dataset_id="sample", kaggle_ref="owner/demo", version=1,
                  sha256={}, schema_sha256=task.fingerprint, archive_sha256="b"*64, retrieved_at="", url="example")
    loaded = LoadedDataset(frame=frame, metadata=task, official={}, source=source, issues=[])
    monkeypatch.setattr(registry, "dataset", lambda d: SimpleNamespace(load=lambda allow_download: loaded))
    monkeypatch.setattr(distribution, "register", lambda s: {"sample": {"approval": None}})
    items = []
    for view in ("joint", "per_column"):
        aid = digest(view)
        row = dict(component="demo", dataset="sample", representation=view, revision="a"*40, artifact_id=aid)
        relative = f"demo/sample/{view}__{aid[:16]}"
        dest = blocks / relative
        dest.mkdir(parents=True)
        ids = [f"csv:{i}" for i in range(len(frame))]
        pd.DataFrame(dict(row_id=ids, p=np.arange(7))).to_parquet(dest / "features.parquet", index=False)
        pd.DataFrame(dict(row_id=ids)).to_parquet(dest / "requests.parquet", index=False)
        sha = {p.name: artifacts.sha256_file(p) for p in dest.glob("*.parquet")}
        meta = dict(row, suite=suite.name, schema="decisionlift.responses/1", row_count=len(frame),
                    class_labels=[], feature_columns=["p"], data_identity=source["data_identity"], sha256=sha)
        resources._write(dest / "identity.json", meta)
        artifacts.write_manifest(dest)
        items.append(dict(row, rows=len(frame), folder=relative, identity_sha256=digest(meta),
                          features_sha256=sha["features.parquet"], requests_sha256=sha["requests.parquet"]))
    index = folder / "response-index.json"
    resources._write(index, dict(schema="decisionlift.response-index/1", suite=suite.name, suite_version=1,
                                 datasets=1, models=1, dataset_sha256={"sample": resources._binding(loaded)},
                                 artifacts=items))
    snap = dict(suite=suite.name, suite_version=1, response_index_sha256=artifacts.sha256_file(index))
    release = resources.pack(suite, blocks, folder, snap)
    resources._write(folder / "release.json", release)
    received = set()

    def download(*, repo_id, revision, repo_type, local_dir, allow_patterns):
        assert revision == "1"*40 and repo_id == "owner/toy" and repo_type == "dataset"
        received.clear()
        for path in folder.rglob("*"):
            name = path.relative_to(folder).as_posix()
            if path.is_file() and any(fnmatch.fnmatchcase(name, pat) for pat in allow_patterns):
                received.add(name)
                dest = Path(local_dir) / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
        return local_dir

    return suite, folder, frame, SimpleNamespace(snapshot_download=download), received


@pytest.mark.parametrize("nested", [False, True])
def test_one_exact_table_one_verified_block(tmp_path, study, monkeypatch, nested):
    from decisionlift.results import hub_layout

    suite, folder, frame, mirror, received = study
    if nested:
        hub_layout.arrange(folder)
    monkeypatch.setattr(fetch, "hub_snapshot", partial(fetch.hub_snapshot, api=mirror))
    root = tmp_path / "local"
    resources.fetch_prepared(suite, root, "sample", revision="1"*40, api=mirror)
    assert not any(name.startswith("features/") for name in received)
    assert not store.record_files(suite.name, root)
    table = api.released_dataset("sample", root=root, suite=suite.name)
    pd.testing.assert_frame_equal(table.frame, frame, check_exact=True)
    metadata = json.loads((folder / "prepared/sample/metadata.json").read_bytes())
    assert set(metadata["outer_cv"]["test_fold_by_row"]) == set(range(5))
    monkeypatch.setitem(sys.modules, "huggingface_hub", mirror)
    fetch.fetch_features(suite, root, component="demo", dataset="sample", representation="joint",
                         revision="1"*40, snapshot=fetch.hub_snapshot)
    assert {name for name in received if name.endswith(".zip")} == {"features/demo/sample/joint.zip"}
    assert not any(name.startswith("prepared/") for name in received)
    block = api.released_features("demo", "sample", "joint", root=root, suite=suite.name,
                                  revision="a"*40, data_identity=table.source["data_identity"])
    assert list(block.p) == list(range(7))
    with pytest.raises(ValueError, match="revision differs"):
        api.released_features("demo", "sample", "joint", root=root, suite=suite.name, revision="b"*40)


def test_tampering_and_unexpected_archive_members_fail_before_use(tmp_path, study):
    suite, folder, _, mirror, _ = study
    root = tmp_path / "install"
    (folder / "prepared/sample/data.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        resources.fetch_prepared(suite, root, "sample", revision="1"*40, api=mirror)
    assert not root.exists()
    doc = json.loads((folder / "response-index.json").read_bytes())
    path = folder / "features/demo/sample/joint.zip"
    with ZipFile(path, "a") as z:
        z.writestr("../unexpected", b"unapproved")
    with pytest.raises(ValueError, match="archive contents"):
        resources._unpack(path, root, doc, doc["artifacts"][0])
    assert not list(root.rglob("unexpected"))


def test_reexecution_allows_only_equivalent_cpu_limits():
    from decisionlift.evaluations.common.predictions import matches_replay

    current = dict(model="ridge", estimator_settings=dict(threads=4, requested_threads=8))
    assert matches_replay(current, digest(dict(model="ridge", estimator_settings=dict(threads=8))))
    assert not matches_replay(current, digest(dict(model="ridge", estimator_settings=dict(threads=2))))
    assert not matches_replay(current, digest(dict(model="other", estimator_settings=dict(threads=8))))


def test_install_rolls_back_preceding_databases(tmp_path, monkeypatch):
    from decisionlift.features.stores.portable_features import _install_stores

    work = tmp_path / "pending"
    work.mkdir()
    pairs = [(work / name, tmp_path / name) for name in ("a.db", "b.db", "c.db")]
    for item, dest in pairs:
        item.write_bytes(b"new")
        if dest.name != "b.db":
            dest.write_bytes(b"old")
    original = Path.replace

    def replace(src, dst):
        if src == pairs[-1][0]:
            raise PermissionError("locked destination")
        return original(src, dst)

    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(PermissionError, match="locked destination"):
        _install_stores(pairs, work)
    assert pairs[0][1].read_bytes() == pairs[-1][1].read_bytes() == b"old"
    assert not pairs[1][1].exists()


def test_pareto_uses_all_eligible_datasets_without_dropping_missing_fits(monkeypatch):
    from decisionlift.evaluations.common.gains import summarize
    from study import group_b_views as views

    monkeypatch.setattr(views, "dataset_rows", lambda: ["ok", "ceiling"])
    monkeypatch.setattr(views, "_paper_predictors", lambda: ["linear"])
    frame = pd.DataFrame(dict(model_id="linear", dataset_id=["ok", "ceiling"],
                              representation="decision/both/one", task_type="binary_classification",
                              baseline=[.5, 1.], raw_gain=[.02, -.001], headroom_share=[.04, np.nan]))
    costs = pd.DataFrame(dict(representation=["decision/both/one"], fit_hours_per_1000_rows=[.3]))
    report = summarize(frame, n_boot=10, expected_datasets=2)
    assert views.pareto_points([report], costs).value.iloc[0] == pytest.approx(.04)
    frame.loc[1, "baseline"] = .9
    assert views.pareto_points([summarize(frame, n_boot=10)], costs).empty

def test_space_file_picker_uses_only_bound_resource_links(study):
    suite, folder, _, _, _ = study
    index = resources.download_index(folder, suite.name)
    assert set(index) == {"prepared/sample/data.parquet", "prepared/sample/metadata.json",
                          "features/demo/sample/joint.zip", "features/demo/sample/per_column.zip"}
    manifest = folder / resources.INDEX
    data = json.loads(manifest.read_bytes())
    data["files"]["features/demo/../../escape.zip"] = "a" * 64
    resources._write(manifest, data)
    with pytest.raises(ValueError, match="bound"):
        resources.download_index(folder, suite.name)
    receipt = folder / "release.json"
    updated = resources.bind(json.loads(receipt.read_bytes()), artifacts.sha256_file(manifest))
    resources._write(receipt, updated)
    with pytest.raises(ValueError, match="Unexpected resource path"):
        resources.download_index(folder, suite.name)


@pytest.fixture
def reviewed(study, tmp_path, monkeypatch):
    from decisionlift.results.hub_tables import frame_fingerprint

    suite, private, frame, *_ = study
    folder = tmp_path / "selected"
    folder.mkdir()
    index = folder / "response-index.json"
    shutil.copyfile(private / index.name, index)
    doc = json.loads(index.read_bytes())
    source = {"id": "sample", "name": "Sample", "source": "fixture", "revision": "table-1"}
    sources = {"suite": suite.name, "suite_version": suite.version, "datasets": [source]}
    resources._write(folder / "sources.json", sources)
    snap = dict(suite=suite.name, suite_version=1, response_index_sha256=artifacts.sha256_file(index),
                records=1, includes_features=False)
    folds = json.loads((private / "prepared/sample/metadata.json").read_bytes())["outer_cv"]
    entry = dict(source, multabench={"study_frame_sha256": frame_fingerprint(frame), "split_id": folds["split_id"]},
                 asset_approvals={})
    monkeypatch.setattr(distribution, "register", lambda s: {"sample": entry})

    def approve(selection):
        for row in selection.reviews(suite, doc, sources):
            flags = (dict(prepared_table=True) if row["asset"] == "table" else
                     dict(features=True, request_identifiers=True, model_terms=True))
            entry["asset_approvals"][row["asset"]] = dict(
                asset_sha256=row["asset_sha256"], reviewer="test reviewer", reviewed="2026-12-15",
                terms="fixture terms", attribution="fixture citation", privacy=True, evidence="fixture review", **flags,
            )

    return suite, folder, doc, sources, snap, entry, approve


@pytest.mark.parametrize("table,feature", [(True, False), (False, True), (True, True)])
def test_only_independently_reviewed_assets_are_distributed(reviewed, tmp_path, table, feature):
    import csv

    import pyarrow as pa
    import pyarrow.parquet as pq

    from decisionlift.results import hub_card, hub_catalogue, hub_layout

    suite, root, doc, sources, snap, entry, approve = reviewed
    choice = distribution.Selection(("sample",) if table else (), (("demo", "sample", "joint"),) if feature else ())
    blocks = tmp_path / "stores"
    with pytest.raises(ValueError, match="publication approval"):
        resources.pack(suite, blocks, root, snap, selection=choice)
    assert not (root / "prepared").exists() and not (root / "features").exists()
    approve(choice)
    # Unrequested numerical files need not be installed. The full response index remains usable.
    for row in doc["artifacts"]:
        if not feature or row["representation"] != "joint":
            (blocks / row["folder"] / "features.parquet").unlink()
    release = resources.pack(suite, blocks, root, snap, selection=choice)
    resources._write(root / "release.json", release)
    assert release["includes_features"] is feature
    expected = {"prepared/sample/data.parquet", "prepared/sample/metadata.json"} if table else set()
    if feature:
        expected.add("features/demo/sample/joint.zip")
    for name in hub_catalogue.TABLES:
        pq.write_table(pa.table({"demo": [1]}), root / f"{name}.parquet")
    guide = hub_card.guide(suite, root, release, repo="owner/toy", space_link="", private_assets=False, selection=choice)
    assert "fixture terms" in guide and "fixture citation" in guide
    snippet = guide.split("```python\n", 1)[1].split("```", 1)[0]
    compile(snippet, "dataset-card", "exec")
    assert "owner/toy" in snippet and hub_layout.PATHS["leaderboard.parquet"] in snippet
    assert "revision=revision" in snippet
    assert "andreasgoethals" not in guide and "MulTaBench" not in guide and "Kickstarter" not in guide
    assert not hub_card.protocol_link(suite)
    for url in ("javascript:bad", "https://me:password@example.org/", "https://example.org/) extra"):
        assert not hub_card.protocol_link(SimpleNamespace(hub={"repository": url}))
    assert hub_card.protocol_link(SimpleNamespace(hub={"repository": "https://example.org/repo"})) == (
        "[Code and protocol](https://example.org/repo)"
    )
    assert ("features.csv" in guide) is feature
    assert ("--features" in guide) is feature
    assert ("--prepared" in guide) is table
    front = resources.card(suite, "---\nconfigs:\n---\n", selection=choice)
    assert ("config_name: sample" in front) is table
    directory = hub_catalogue.build(suite, root, private_assets=False, selection=choice)
    rows = list(csv.DictReader(directory["catalogue/datasets.csv"].decode().splitlines()))
    assert bool(rows[0]["table"]) is table
    assert ("catalogue/features.csv" in directory) is feature
    if feature:
        assert b"joint.zip" in directory["catalogue/features.csv"]
        assert b"per_column.zip" not in directory["catalogue/features.csv"]
    if table:
        assert b"fixture review" not in (root / "prepared/sample/metadata.json").read_bytes()
    hub_layout.arrange(root)
    assert set(resources.download_index(root, suite.name, public_only=True)) == expected
    assert set(resources.check(root, suite.name, selection=choice)[1]) == expected
    resources.verify_selection(suite, root, choice, doc, sources)
    with pytest.raises(ValueError, match="does not offer"):
        resources.check(root, suite.name, selected=["features/demo/sample/per_column.zip"])
    with pytest.raises(ValueError, match="manifest"):
        resources.check(root, suite.name)
    entry["asset_approvals"].clear()
    with pytest.raises(ValueError, match="publication approval"):
        resources.verify_selection(suite, root, choice, doc, sources)


def test_one_model_revision_does_not_authorise_another(reviewed):
    suite, _, doc, sources, _, entry, approve = reviewed
    choice = distribution.Selection(("sample",), (("demo", "sample", "joint"),))
    approve(choice)
    joint = next(row for row in doc["artifacts"] if row["representation"] == "joint")
    sibling = next(row for row in doc["artifacts"] if row["representation"] == "per_column")
    sibling["revision"] = "changed"
    choice.require_approved(suite, doc, sources)
    for field in ("revision", "features_sha256", "requests_sha256", "identity_sha256"):
        original = joint[field]
        joint[field] = "changed"
        assert [x["approved"] for x in choice.reviews(suite, doc, sources)] == [True, False]
        joint[field] = original
    for flag in ("request_identifiers", "model_terms", "features", "privacy"):
        entry["asset_approvals"]["demo/joint"][flag] = False
        with pytest.raises(ValueError, match="publication approval"):
            choice.require_approved(suite, doc, sources)
        entry["asset_approvals"]["demo/joint"][flag] = True
    entry["multabench"]["study_frame_sha256"] = "changed"
    assert [x["approved"] for x in choice.reviews(suite, doc, sources)] == [False, True]
    sources["datasets"][0]["revision"] = "new source"
    assert not any(x["approved"] for x in choice.reviews(suite, doc, sources))
    with pytest.raises(ValueError, match="Duplicate"):
        distribution.Selection(("sample", "sample"))
    with pytest.raises(ValueError, match="joint or per_column"):
        distribution.Selection(features=(("demo", "sample", "*"),))


def test_changed_prepared_fold_fails_even_with_a_new_metadata_checksum(study):
    suite, root, _, mirror, _ = study
    path = root / "prepared/sample/metadata.json"
    meta = json.loads(path.read_bytes())
    folds = meta["outer_cv"]["test_fold_by_row"]
    folds[0] = (folds[0] + 1) % 5
    resources._write(path, meta)
    with pytest.raises(ValueError, match="Incorrect prepared test folds"):
        resources._read(path.parent, "sample", json.loads(
            (root / "response-index.json").read_bytes())["dataset_sha256"]["sample"])
    with pytest.raises(ValueError, match="private research history"):
        resources.download_index(root, suite.name, public_only=True)


@pytest.mark.parametrize("with_table", [False, True])
def test_compact_publication_binds_selection_approvals_and_exact_payloads(reviewed, tmp_path, with_table):
    from decisionlift.results import compact, hub_card, hub_catalogue, hub_layout, summaries

    suite, folder, _, sources, _, entry, approve = reviewed
    choice = (distribution.Selection(tables=("sample",)) if with_table else
              distribution.Selection(features=(("demo", "sample", "joint"),)))
    approve(choice)
    bundle = tmp_path / "source" / suite.name
    tables = bundle / "summaries"
    tables.mkdir(parents=True)
    sources.update(records=0, record_sha256={}, headline={"status": "confirmed"})
    resources._write(tables / "sources.json", sources)
    for name in summaries.TABLES:
        frame = pd.DataFrame(columns=["evaluation", "component", "dataset", "sha256"])
        frame.to_csv(tables / f"{name}.csv", index=False)
        frame.to_parquet(tables / f"{name}.parquet", index=False)
    artifacts.write_manifest(tables)
    shutil.copyfile(folder / "response-index.json", bundle / "response-index.json")
    snap = distribution.release_snapshot(suite, bundle, responses=False)
    release_root = tmp_path / "public"
    front = compact.pack(bundle, release_root)
    release = resources.pack(suite, tmp_path / "stores", release_root, snap, selection=choice)
    resources._write(release_root / "release.json", release)
    guide = hub_card.guide(suite, release_root, release, repo="owner/toy", space_link="",
                           private_assets=False, selection=choice)
    (release_root / "README.md").write_text(resources.card(suite, front, selection=choice) + guide, encoding="utf-8")
    hub_catalogue.write(suite, release_root, private_assets=False, selection=choice)
    hub_layout.arrange(release_root)
    expected = publishing.stage_review(release_root, release["snapshot_sha256"], False, suite, selection=choice)
    paths = publishing._dataset_files(release_root, expected, suite, selection=choice)
    assert ("features/demo/sample/joint.zip" in paths) is not with_table
    assert "features/demo/sample/per_column.zip" not in paths
    assert ("prepared/sample/data.parquet" in paths) is with_table
    with pytest.raises(ValueError):
        publishing._dataset_files(release_root, expected, suite)
    with pytest.raises(ValueError):
        publishing._dataset_files(release_root, expected, suite, private_assets=True)
    approval = entry["asset_approvals"].pop("table" if with_table else "demo/joint")
    with pytest.raises(ValueError, match="publication approval"):
        publishing._dataset_files(release_root, expected, suite, selection=choice)
    entry["asset_approvals"]["table" if with_table else "demo/joint"] = approval
    payload = release_root / ("prepared/sample/data.parquet" if with_table else "features/demo/sample/joint.zip")
    payload.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        publishing._dataset_files(release_root, expected, suite, selection=choice)
