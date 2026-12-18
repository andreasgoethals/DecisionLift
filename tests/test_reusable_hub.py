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
                              baseline=[.5, .99], raw_gain=[.02, .001], headroom_share=[.04, np.nan]))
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
