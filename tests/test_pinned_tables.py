"""The offline, public and installed readers must agree on each table's identity."""

import json
import tomllib
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from decisionlift import api, suites
from decisionlift.results.hub_tables import _restore, frame_fingerprint


def test_installed_resources_cover_each_study_table_and_site_asset():
    project = Path(__file__).resolve().parents[1]
    settings = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = settings["tool"]["setuptools"]["package-data"]
    folder = Path(suites.__file__).parent
    spec = suites.load()
    partition = folder / "partitions" / f"{spec.name}.parquet"
    for package, base, expected in (
        ("decisionlift.suites", folder, {partition, folder / "attestations" / f"{spec.name}.json",
                                        folder / "redistribution" / f"{spec.name}.json"}),
        ("decisionlift.reporting", folder.parent / "reporting",
         {p for p in (folder.parent / "reporting/assets").iterdir() if p.suffix in {".js", ".css", ".html"}}),
    ):
        shipped = {p for pattern in patterns[package] for p in base.glob(pattern)}
        assert expected and expected <= shipped
    register = json.loads((folder / "redistribution" / f"{spec.name}.json").read_bytes())["datasets"]
    rows = pq.read_table(partition).to_pylist()
    assert len(rows) == len(spec.datasets)
    assert {row["dataset"] for row in rows} == set(spec.datasets)
    for row in rows:
        ref = register[row["dataset"]]["multabench"]
        assert row["ordered_values_sha256"] == ref["study_frame_sha256"]
        assert row["split_id"] == ref["split_id"]
        assert len(row["test_fold_by_row"]) == ref["rows"] == row["rows"]
        assert set(row["test_fold_by_row"]) == set(range(5))


def test_changed_order_is_detected():
    original = pd.DataFrame({"n": [1., 2.], "text": ["a", float("nan")]}, dtype=object)
    original["n"] = original["n"].astype(float)
    ref = {"rows": 2, "study_dtypes": ["float64", "object"], "study_frame_sha256": frame_fingerprint(original)}
    pd.testing.assert_frame_equal(_restore(original.copy(), ref), original)
    with pytest.raises(ValueError, match="Ordered values"):
        _restore(original.iloc[::-1], ref)


def test_tampered_offline_metadata_fails_without_network_access(tmp_path):
    spec = suites.load()
    key = next(iter(spec.datasets))
    sources = json.loads((Path(suites.__file__).parent / "redistribution" / f"{spec.name}.json").read_bytes())
    folder = tmp_path / sources["datasets"][key]["multabench"]["repo"].split("/")[-1]
    folder.mkdir()
    (folder / "metadata.json").write_text("{}")
    with pytest.raises(ValueError, match="Incorrect pinned"):
        api.multabench_dataset(key, data_dir=tmp_path)
