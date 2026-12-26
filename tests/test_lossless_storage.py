"""Lossless physical consolidation must not change any private or exchange bytes."""

import hashlib
import json
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest

from decisionlift.core.utils.serialization import digest
from decisionlift.evaluations.common import predictions, seal_predictions
from decisionlift.features.extraction import token_storage
from decisionlift.results import artifacts, packed_predictions, prediction_codec, prediction_index


def _study(tmp_path):
    source = tmp_path / "live/results"
    target = tmp_path / "sealed/results"
    private = source / "evaluation/toy.sqlite3"
    rng = np.random.default_rng(128)
    df = pd.DataFrame({"row_id": [f"orig:{i}" for i in range(2500)],
                       "y_true": rng.random(2500), "prediction": rng.random(2500)})
    originals = {}
    with predictions.connect(private) as db:
        for i in range(2):
            recipe = {"dataset_id": "toy", "outer_fold": 0, "model": i}
            data = df.to_parquet(index=False)
            sha = hashlib.sha256(data).hexdigest()
            body = {"metadata": {**recipe, "prediction_role": "outer_test",
                                 "fold_recipe_id": digest(recipe)},
                    "predictions": {"sha256": sha}}
            key = str(i)
            db.execute("INSERT INTO records VALUES (?,?,?)", (key, json.dumps(body), data))
            db.execute("INSERT INTO folds VALUES (?,?,?)",
                       (digest(recipe), json.dumps(recipe), json.dumps([{"id": key, "sha256": digest(body)}])))
            frame = df[["row_id", "prediction"]].copy()
            if i:
                frame.iloc[0, 1] = -1.0  # Different publication must fall back, never be rounded.
            path = artifacts.write_predictions(
                source / "predictions", frame, evaluation="B5", component=f"model_{i}",
                component_kind="test", dataset="toy", arm="both", predictor="linear",
                task_type="regression", fold=0, extra={"fold_recipe_id": digest(recipe)}, packed=True)
            originals[target / path.relative_to(source)] = artifacts.prediction_bytes(path)
    return source, target, originals


def test_sealed_pair_reopens_under_an_arbitrary_staging_name(tmp_path):
    source, target, originals = _study(tmp_path)
    staged = tmp_path / "independent-check"
    seal_predictions.stage(source, staged, "B5", "toy")
    for path, data in originals.items():
        member = staged / path.relative_to(target)
        assert artifacts.prediction_bytes(member) == data
        assert artifacts.prediction_files(member.parents[2]) == [member]


@pytest.mark.parametrize("legacy", [False, True])
def test_seal_roundtrip(tmp_path, legacy):
    source, target, originals = _study(tmp_path)
    if legacy:
        for path, data in originals.items():
            path = source / path.relative_to(target)
            path.parent.mkdir(parents=True)
            path.write_bytes(data)
            artifacts.write_manifest(path.parent)
            (path.parents[2] / packed_predictions.NAME).unlink()
    proof = seal_predictions.stage(source, target, "B5", "toy")
    assert proof["evidence"]["exports"]["members"] == 2
    assert proof["evidence"]["exports"]["projected"] == 1
    expanded = tmp_path / "recovery/results"
    restored = seal_predictions.expand(target, expanded, "B5", "toy")
    assert restored == {"private": proof["evidence"]["private"], "members": 2}
    with predictions.readonly(expanded / "evaluation/toy.sqlite3") as db:
        assert all(raw.startswith(b"PAR1") for raw, in db.execute("SELECT predictions FROM records"))
    for path, data in originals.items():
        assert artifacts.prediction_bytes(expanded / path.relative_to(target)) == data
    with pytest.raises(FileExistsError):
        seal_predictions.expand(target, expanded, "B5", "toy")
    assert artifacts.prediction_files(target / "predictions") == sorted(originals)
    private = target / "evaluation/toy.sqlite3"
    with predictions.readonly(private) as db:
        assert db.execute("SELECT COUNT(*) FROM parquet_prefixes").fetchone() == (1,)
    assert predictions.merge(private, source / "evaluation/toy.sqlite3") == "merged"
    assert predictions.merge(source / "evaluation/toy.sqlite3", private) == "merged"
    assert predictions.merge(private, tmp_path / "restored/toy.sqlite3") == "merged"
    raw_import = tmp_path / "imported/toy.sqlite3"
    assert predictions.merge(expanded / "evaluation/toy.sqlite3", raw_import) == "merged"
    with predictions.readonly(raw_import) as db:
        assert db.execute("SELECT COUNT(*) FROM parquet_prefixes").fetchone() == (1,)
    assert predictions.merge(private, raw_import) == "merged"
    for path, data in originals.items():
        cell = path.parents[2]
        assert artifacts.prediction_files(cell) == [path]
        assert artifacts.prediction_bytes(path) == data
        assert artifacts.prediction_files(path.parent) == [path]
        assert list(artifacts.read_predictions(path)[0]) == ["row_id", "prediction"]
        with pytest.raises(FileExistsError):
            packed_predictions.put(path, data)
        out = artifacts.export_prediction_cell(target / "predictions", tmp_path / "exchange",
                                               evaluation="B5", component=cell.parent.name, dataset="toy")
        assert (out / path.relative_to(cell)).read_bytes() == data
        if legacy:
            original = source / path.relative_to(target)
            assert ((out / path.relative_to(cell)).parent / artifacts.MANIFEST).read_bytes() == (
                original.parent / artifacts.MANIFEST
            ).read_bytes()
    with predictions.connect(private) as db:
        db.execute("UPDATE parquet_prefixes SET prefix=x'01'")
    with pytest.raises(ValueError, match="prefix"):
        artifacts.prediction_bytes(next(iter(originals)))
    assert artifacts.prediction_bytes(list(originals)[1]) == list(originals.values())[1]


def test_incremental_reseal_preserves_all_predictions_and_rejects_overlap(tmp_path):
    source, target, originals = _study(tmp_path)
    seal_predictions.stage(source, target, "B5", "toy")
    frame = pd.DataFrame({"row_id": ["r"], "prediction": [1.0]})
    extra = artifacts.write_predictions(
        target / "predictions", frame, evaluation="B5", component="model_0", component_kind="test",
        dataset="toy", arm="both", predictor="linear", task_type="regression", fold=1, packed=True,
    )
    originals[extra] = artifacts.prediction_bytes(extra)
    newer = tmp_path / "next/results"
    with pytest.raises(ValueError, match="Additional live"):
        seal_predictions.expand(target, newer, "B5", "toy")
    receipt = seal_predictions.stage(target, newer, "B5", "toy")
    assert receipt["evidence"]["exports"]["members"] == 3
    assert "predictions/B5/@toy.folds.sqlite3" in receipt["source"]
    recovered = tmp_path / "restore/results"
    seal_predictions.expand(newer, recovered, "B5", "toy")
    for folder in (target, newer, recovered):
        assert {p.relative_to(folder): artifacts.prediction_bytes(p)
                for p in artifacts.prediction_files(folder / "predictions")} == {
                    k.relative_to(target): v for k, v in originals.items()
                }
    path, original = next(iter(originals.items()))
    path.parent.mkdir(parents=True)
    path.write_bytes(original)
    artifacts.write_manifest(path.parent)
    with pytest.raises(ValueError, match="Duplicate prediction member"):
        seal_predictions.stage(target, tmp_path / "duplicate/results", "B5", "toy")


def test_read_session_reuses_one_snapshot_then_checks_again(tmp_path, monkeypatch):
    source, target, originals = _study(tmp_path)
    seal_predictions.stage(source, target, "B5", "toy")
    read = prediction_index._read
    opens = []

    def spy(path):
        opens.append(path)
        return read(path)

    monkeypatch.setattr(prediction_index, "_read", spy)
    first = next(iter(originals))
    with prediction_index.session():
        for _ in range(5):
            assert artifacts.prediction_bytes(first) == originals[first]
    assert len(opens) == 2
    private = target / "evaluation/toy.sqlite3"
    with predictions.connect(private) as db:
        db.execute("UPDATE parquet_prefixes SET prefix=x'01'")
    with prediction_index.session() as reader:
        with pytest.raises(ValueError, match="prefix"):
            artifacts.prediction_bytes(first)
        assert reader.path is None


def test_relative_sealed_cell_cannot_be_duplicated(tmp_path, monkeypatch):
    source, target, originals = _study(tmp_path)
    seal_predictions.stage(source, target, "B5", "toy")
    path, data = next(iter(originals.items()))
    for root in (target / "predictions", path.parents[2].parent):
        # A previous sealed run has no physical per-model directory. Mimic a
        # resumed writer entering the parent before adding a new live cell.
        root.mkdir(exist_ok=True)
        monkeypatch.chdir(root)
        relative = path.relative_to(root)
        assert artifacts.prediction_files(relative.parents[2]) == [relative]
        assert artifacts.prediction_bytes(relative) == data
        with pytest.raises(FileExistsError, match="sealed"):
            packed_predictions.put(relative, data)


def test_private_recovery_must_be_explicit(tmp_path):
    source, sealed, _ = _study(tmp_path)
    proof = seal_predictions.stage(source, sealed, "B0", "toy")
    target = tmp_path / "restored/results"
    with pytest.raises(ValueError):
        seal_predictions.expand(sealed, target, "B0", "toy")
    assert seal_predictions.expand(sealed, target, "B0", "toy", private_only=True) == {
        "private": proof["evidence"]["private"], "members": 0,
    }


def test_identical_merge_verifies_destination_prefix(tmp_path):
    source, sealed, _ = _study(tmp_path)
    seal_predictions.stage(source, sealed, "B5", "toy")
    private = sealed / "evaluation/toy.sqlite3"
    copy = tmp_path / "copy/toy.sqlite3"
    predictions.merge(private, copy)
    with closing(sqlite3.connect(copy)) as db, db:
        db.execute("UPDATE parquet_prefixes SET prefix=x'01'")
    with pytest.raises(ValueError, match="prefix"):
        predictions.merge(private, copy)


def test_index_rejects_bad_sources(tmp_path):
    source, target, originals = _study(tmp_path)
    path = next(iter(originals))
    with closing(sqlite3.connect(source / path.parents[2].relative_to(target) / packed_predictions.NAME)) as db:
        db.execute("UPDATE folds SET sha256='wrong'")
        db.commit()
    with pytest.raises(ValueError, match="Corrupt published"):
        seal_predictions.stage(source, target, "B5", "toy")
    with pytest.raises(ValueError, match="separate"):
        seal_predictions.stage(source, source, "B5", "toy")
    with pytest.raises(ValueError, match="Truncated"):
        prediction_codec.unpack(None, b"DLZ1")
    with pytest.raises(ValueError, match="checksum"):
        prediction_index.decode(None, ("wrong", None, b"no"))


@pytest.mark.parametrize("sequences", [False, True])
def test_token_pages_are_physical_only(tmp_path, sequences):
    a, b = tmp_path / "old.db", tmp_path / "new.db"
    with closing(sqlite3.connect(a)) as db:
        db.executescript("""
        CREATE TABLE identity(id INTEGER PRIMARY KEY, recipe_json TEXT);
        CREATE TABLE prepared_tokens(payload_sha256 TEXT PRIMARY KEY, content BLOB) WITHOUT ROWID;
        CREATE TABLE counts(dataset_id TEXT, input_no INTEGER, input_tokens INTEGER);
        CREATE TABLE dataset_summaries(dataset_id TEXT PRIMARY KEY,summary_json TEXT);
        INSERT INTO identity VALUES (1,'{}');
        INSERT INTO counts VALUES ('x',1,22);
        INSERT INTO dataset_summaries VALUES ('x','{}');
        """)
        if sequences:
            db.executescript("""
            CREATE TABLE sequence_overflows(dataset_id TEXT,input_no INTEGER,longest INTEGER);
            INSERT INTO sequence_overflows VALUES ('x',1,21);
            """)
        db.executemany("INSERT INTO prepared_tokens VALUES (?,?)",
                       [(str(i), b"t" * 1536) for i in range(500)])
        db.commit()
        old = db.execute("PRAGMA page_size").fetchone()
        token_storage.configure(db, True)
        assert db.execute("PRAGMA page_size").fetchone() == old
    proof = token_storage.stage(a, b)
    assert proof["rows"]["prepared_tokens"] == 500
    if sequences:
        assert proof["rows"]["sequence_overflows"] == 1
        with closing(sqlite3.connect(b)) as db, db:
            db.execute("UPDATE sequence_overflows SET longest=20")
        assert token_storage.fingerprint(b)["sha256"] != proof["sha256"]
        with closing(sqlite3.connect(b)) as db, db:
            db.execute("UPDATE sequence_overflows SET longest=21")
    assert proof["after"] < proof["before"]
    with pytest.raises(FileExistsError):
        token_storage.stage(a, b)
    with closing(sqlite3.connect(b)) as db, db:
        db.execute("UPDATE dataset_summaries SET summary_json='changed'")
    assert token_storage.fingerprint(b)["sha256"] != proof["sha256"]
    with closing(sqlite3.connect(":memory:")) as db:
        token_storage.configure(db, True)
        assert db.execute("PRAGMA page_size").fetchone() == (65536,)
