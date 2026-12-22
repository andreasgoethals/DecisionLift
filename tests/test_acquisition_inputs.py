"""Exercise the acquisition reader against the private B1 SQLite format with invented data."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from decisionlift.core.utils.serialization import canonical_json, digest
from decisionlift.evaluations.common import predictions
from study import acquisition_inputs as source


def _study(tmp_path, monkeypatch, task="binary_classification", *, fault=None):
    labels = {"binary_classification": ("bad", "good"),
              "multiclass_classification": ("C", "A", "B"), "regression": ()}[task]
    n = 30
    rows = np.arange(n)
    frame = pd.DataFrame({
        "first": [None, "repeat", "repeat", "novel", "repeat", "  "] * 5,
        "second": [None if i % 2 == 0 else str(i) for i in rows],
        "target": [labels[i % len(labels)] if labels else float(i**2) for i in rows],
    })
    meta = SimpleNamespace(
        dataset_id="toy", classes=labels, task_type=task, text_columns=("first", "second"),
        target="target", fingerprint="schema",
    )
    ds = SimpleNamespace(metadata=meta, frame=frame, source={"data_identity": "rows"})
    monkeypatch.setattr(source, "dataset", lambda d: SimpleNamespace(load=lambda **kw: ds))
    selector = {"provider": "p", "model": "m", "version": "v"}
    monkeypatch.setattr(source, "load_yaml", lambda n: {
        "candidate_models": ["model"], "random_seed": 1, "feature_selectors": {"p": selector},
    })
    monkeypatch.setattr(source, "cohort_record", lambda *a, **k: {
        "decision_roster": ["p"], "decision_model_versions": [selector],
    })
    loaded = []

    def block(did, provider, mode, main):
        loaded.append((provider, mode))
        refs = []
        for i in rows:
            left = frame["first"][i]
            left = left if left and left.strip() else None
            right = frame["second"][i]
            # Single present fields can share a key across different views.
            combined = (f"{left}/{right}" if left and right else left or right)
            items = [("all_text", combined)] if mode == "joint" else [
                ("text_000", left), ("text_001", right),
            ]
            refs.extend((f"csv:{i}", slot, key) for slot, key in items)
        requests = pd.DataFrame(refs[::-1], columns=["row_id", "group", "request_key"])
        identity = dict(dataset_id=did, data_identity="rows", task_schema_sha256="schema",
                        provider=provider, representation=mode)
        if fault == "presence":
            requests.loc[requests.row_id.eq("csv:0"), "request_key"] = "impossible"
        return SimpleNamespace(
            manifest=dict(identity=identity, text_columns=meta.text_columns, artifact_id=mode),
            requests=requests,
        ), "source"

    monkeypatch.setattr(source, "load_decision_block", block)
    read = source.AcquisitionInputs("toy")
    db_path = tmp_path / "toy.sqlite3"
    monkeypatch.setattr(predictions, "database", lambda *args, **kwargs: db_path)
    with predictions.connect(db_path) as db:
        for i, (train, test) in enumerate(read._folds):
            for view in (None, "joint", "both"):
                if fault == "missing" and i == 4 and view == "both":
                    continue
                artifacts = {"joint": ["joint"], "both": ["per_column", "joint"], None: []}[view]
                if fault == "artifact" and view == "both":
                    artifacts = ["old", "joint"]
                recipe = dict(
                    dataset_id="toy", data_identity="rows", task_schema_sha256="schema",
                    model_id="model", task_type=task,
                    checkpoint_id="other" if fault == "checkpoint" and view else "checkpoint",
                    feature_set=f"non_text_plus_{view}" if view else "non_text",
                    feature_artifact_ids=artifacts, estimator_settings={"threads": 1},
                    representation_recipe={
                        "provider": "p", "selector": selector,
                        **({"view": "probabilities"} if not labels and fault != "old_mean" else {}),
                    } if view else {},
                    split_id="foreign" if fault == "split" else read.split_id, outer_fold=i,
                    protocol_versions={"b1": 1}, binary_threshold_policy="fixed_0_5",
                )
                key = digest(recipe)
                table = pd.DataFrame({"row_id": [f"csv:{j}" for j in test],
                                      "y_true": frame.target.to_numpy()[test]})
                if fault == "baseline_row" and not view:
                    table.loc[0, "row_id"] = "csv:foreign"
                if fault == "augmented_label" and view:
                    table.loc[0, "y_true"] = "wrong"
                if labels:
                    p = np.full((len(test), len(labels)), 1.0 / len(labels))
                    if view:
                        p = (p + np.eye(len(labels))[test % len(labels)]) / 2
                    for j in range(len(labels)):
                        table[f"p_c{j:03d}"] = p[:, j]
                else:
                    table["prediction"] = table.y_true + (1.0 if view else 2.0)
                data = table.to_parquet(index=False)
                metadata = dict(
                    **recipe, fold_recipe_id=key, prediction_role="outer_test",
                    n_train=len(train), class_order=list(labels),
                    positive_class=labels[1] if len(labels) == 2 else None,
                )
                if fault == "class_order" and not view:
                    metadata["class_order"].reverse()
                body = dict(metadata=metadata, predictions={"sha256": hashlib.sha256(data).hexdigest()})
                if fault == "corrupt" and view:
                    data = b"corrupt"
                db.execute("INSERT INTO records VALUES (?,?,?)", (key, canonical_json(body), data))
                refs = [{"id": key, "sha256": digest(body)}]
                db.execute("INSERT INTO folds VALUES (?,?,?)", (key, canonical_json(recipe), canonical_json(refs)))
    return read, loaded


@pytest.mark.parametrize("task", ["binary_classification", "multiclass_classification", "regression"])
def test_acquisition_reads_only_paired_outer_predictions(tmp_path, monkeypatch, task):
    read, loaded = _study(tmp_path, monkeypatch, task)
    pairs = list(read.folds())
    assert len(pairs) == 10
    assert loaded == [("p", "joint"), ("p", "per_column")]
    assert len({p.recipe_id for p in pairs}) == 2
    assert len({p.baseline_recipe_id for p in pairs}) == 1
    for fold in pairs:
        assert fold.split_id == read.split_id
        train = np.setdiff1d(np.arange(30), fold.row_ids)
        assert fold.features.shape == (len(fold.row_ids), len(fold.feature_names))
        assert np.isfinite(fold.features).all()
        assert fold.positive_index == (1 if task == "binary_classification" else None)
        if task == "regression":
            assert fold.variance == pytest.approx(np.var(train**2))
            np.testing.assert_array_equal(fold.y, fold.row_ids**2)
            np.testing.assert_allclose(fold.benefit, 3 / fold.variance)
            assert fold.entropy is None
        else:
            assert fold.variance is None
            np.testing.assert_array_equal(fold.y, fold.row_ids % len(fold.classes))
            np.testing.assert_allclose(fold.entropy, 1)
            np.testing.assert_allclose(fold.benefit, np.log((len(fold.classes) + 1) / 2))
    for a, b in zip(pairs[:5], pairs[5:], strict=True):
        np.testing.assert_array_equal(a.features, b.features)
        np.testing.assert_array_equal(a.keys[:, 0], b.keys[:, 0])


def test_train_cache_and_signals_do_not_see_other_test_rows(tmp_path, monkeypatch):
    read, _ = _study(tmp_path, monkeypatch)
    x = read.ds.frame[["first", "second"]].replace("  ", None)
    folds = list(read.folds(view="both"))
    joint_keys = {i: k for f in folds for i, k in zip(f.row_ids, f.keys[:, 0], strict=True)}
    for f in folds:
        train = np.setdiff1d(np.arange(30), f.row_ids)
        reference = x.iloc[train]
        for j, r in enumerate(f.row_ids):
            row = x.iloc[r].dropna()
            counts = [reference[col].eq(value).sum() for col, value in row.items()]
            assert f.novelty[j] == pytest.approx(counts.count(0) / max(1, len(row)))
            assert f.repetition[j] == pytest.approx(
                sum(np.log1p(counts)) / np.log1p(len(train)) / max(1, len(row))
            )
            assert f.missing_fraction[j] == (2 - len(row)) / 2
            assert f.length[j] == sum(map(len, row))
            present = f.keys[j][f.keys[j] >= 0]
            assert len(present) == len(set(present)) == [0, 1, 3][len(row)]
            if r % 2:  # Every nonempty second field is unique, so must be purchased.
                assert joint_keys[r] not in f.training_keys
                assert present[-1] not in f.training_keys
            elif len(row):
                assert joint_keys[r] in f.training_keys
            assert -1 not in f.training_keys
    counts = read.request_counts("p")
    assert len(counts) == 10
    assert sum(c["free_rows"] for c in counts if c["view"] == "joint") == 15


def test_same_text_elsewhere_in_test_batch_is_still_novel():
    ds = SimpleNamespace(
        metadata=SimpleNamespace(text_columns=("text",)),
        frame=pd.DataFrame({"text": ["seen", "seen", "new", "new"]}),
    )
    a, b = np.array([0, 1]), np.array([2, 3])
    _, length, missing, novelty, repetition = source._text_signals(ds, [(a, b), (b, a)])
    np.testing.assert_array_equal(length, [4, 4, 3, 3])
    np.testing.assert_array_equal(missing, 0)
    np.testing.assert_array_equal(novelty, 1)
    np.testing.assert_array_equal(repetition, 0)


def test_cache_resets_between_outer_deployments(tmp_path, monkeypatch):
    read, _ = _study(tmp_path, monkeypatch)
    # A unique request in a test fold is present in all four other training sets.
    # A cache shared across simulations would therefore eliminate its cost.
    folds = list(read.folds(view="joint"))
    for i, current in enumerate(folds):
        unique = current.keys[current.row_ids % 2 == 1, 0]
        assert not np.isin(unique, current.training_keys).any()
        for j, other in enumerate(folds):
            if i != j:
                assert np.isin(unique, other.training_keys).all()


@pytest.mark.parametrize(("fault", "error"), [
    ("presence", "availability"), ("missing", "Incomplete"), ("artifact", "artifact IDs"),
    ("checkpoint", "settings"), ("split", "outer partition"), ("corrupt", "Corrupt prediction"),
    ("baseline_row", "rows or labels"), ("augmented_label", "rows or labels"),
    ("class_order", "class order"),
])
def test_acquisition_refuses_unpaired_or_misaligned_inputs(tmp_path, monkeypatch, fault, error):
    read, _ = _study(tmp_path, monkeypatch, fault=fault)
    with pytest.raises(ValueError, match=error):
        list(read.folds())


def test_implicit_regression_mean_is_not_the_nine_probability_view(tmp_path, monkeypatch):
    read, _ = _study(tmp_path, monkeypatch, task="regression", fault="old_mean")
    with pytest.raises(ValueError, match="Incomplete B1 folds"):
        list(read.folds())
