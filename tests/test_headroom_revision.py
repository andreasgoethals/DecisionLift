"""Replay signed historical inputs under the amended gap rule without mutating them."""

import numpy as np
import pandas as pd
import pytest

from decisionlift.evaluations.common import study_export
from decisionlift.results.metrics import HEADROOM_RULE
from study import group_b_export as exports


def _archive(tmp_path, study, *, version=1, identity=None):
    roster = exports.decision_roster()
    tables = {name: pd.DataFrame() for name in exports.tables_for(study)}
    tables["dataset_gains"] = pd.DataFrame([
        dict(dataset_id="BIN_TEXT_JIGSAW_TOXICITY", task_type="binary_classification",
             model_id="linear", family="decision", representation=f"decision/both/{provider}",
             baseline=.99, augmented=.995, raw_gain=.005, headroom_share=np.nan,
             training_size=128, draw=draw)
        for provider in roster for draw in range(5 if study == "B5" else 1)])
    tables["summary"] = pd.DataFrame({"headroom_datasets": [0]})
    return study_export.write_export(
        tmp_path / f"{study}.zip", tables, schema=exports.SCHEMA, origin="fixture",
        identity=identity or exports.analysis_identity(study, b5_version=version),
        run={"versions": {study: version}})


def test_archived_gains_and_medians_replay_without_changes_to_the_source(tmp_path):
    path = _archive(tmp_path, "B1")
    before = path.read_bytes()
    original, source = exports.read("B1", target=path, original=True)
    frames, receipt = exports.read("B1", target=path)
    assert before == path.read_bytes()
    assert receipt["sha256"] == source["sha256"]
    assert receipt["analysis_headroom_rule"] == HEADROOM_RULE
    assert original["dataset_gains"].headroom_share.isna().all()
    assert original["summary"].headroom_datasets.item() == 0
    for key in ("dataset_gains", "median_gains"):
        np.testing.assert_allclose(frames[key].headroom_share, .5)
        np.testing.assert_allclose(frames[key].raw_gain, .005)
    for key in ("summary", "median_summary"):
        assert frames[key].headroom_datasets.eq(1).all()
        assert not frames[key].complete_panel.any()
    with pytest.raises(ValueError, match="configuration differs"):
        exports.read("B1", target=_archive(tmp_path, "B1", identity="unrelated"))


def test_b5_editions_do_not_mix_or_replace_the_original(tmp_path):
    path = _archive(tmp_path, "B5")
    frames, receipt = exports.read("B5", target=path)
    assert receipt["b5_version"] == 1
    assert min(exports.b5_config(receipt)["training_sizes"]) == 128
    from study import study_audit

    plan = pd.DataFrame({"phase": ["B4", "B4", "B5", "B5"], "training_size": [None, None, 32, 128],
                         "feature_set": ["original_features", "original_features_plus_both", "non_text", "non_text"]})
    audit = pd.DataFrame()
    audit.attrs["receipts"] = {"B5": receipt}
    assert study_audit.export_plan(plan, audit).index.tolist() == [0, 3]
    assert frames["slopes"].planned_sizes.eq(8).all()  # Jigsaw belongs to the extended curve.
    assert np.isclose(frames["size_gains"].headroom_share, .5).all()
    before = path.read_bytes()
    frozen = exports.preserve_previous_b5(path)
    assert frozen != path and frozen.read_bytes() == before
    assert exports.preserve_previous_b5(path) == frozen
    path = _archive(tmp_path, "B5", version=2)
    fresh, receipt = exports.read("B5", target=path)
    assert receipt["b5_version"] == 2
    assert min(exports.b5_config(receipt)["training_sizes"]) == 32
    audit.attrs["receipts"] = {"B5": receipt}
    assert study_audit.export_plan(plan, audit).index.tolist() == [0, 2, 3]
    assert fresh["slopes"].planned_sizes.eq(10).all()
    assert "input_guard" not in exports.b5_config(receipt)["linear_regression"]
    second = path.read_bytes()
    v2 = exports.preserve_previous_b5(path)
    assert v2 != frozen and v2.read_bytes() == second
    path = _archive(tmp_path, "B5", version=3)
    _, receipt = exports.read("B5", target=path)
    assert receipt["b5_version"] == 3
    assert exports.b5_config(receipt)["linear_regression"]["input_guard"] == "training_range"
    assert exports.preserve_previous_b5(path) is None
    assert frozen.read_bytes() == before and v2.read_bytes() == second
    for version, claimed in ((1, 2), (2, 3), (3, 2)):
        bad = _archive(tmp_path, "B5", version=claimed, identity=exports.analysis_identity("B5", b5_version=version))
        with pytest.raises(ValueError, match="version disagrees"):
            exports.read("B5", target=bad)


def test_partial_b5_build_cannot_replace_the_reviewed_export(tmp_path, monkeypatch):
    target = _archive(tmp_path, "B5")
    before = target.read_bytes()
    tables = {name: pd.DataFrame() for name in exports.tables_for("B5")}
    tables["coverage"] = pd.DataFrame({"complete_arms": [3, 1], "planned_arms": [3, 2]})
    monkeypatch.setattr(study_export, "require_export_allocation", lambda *a: None)
    monkeypatch.setattr(exports, "export_path", lambda *a: target)
    monkeypatch.setattr(exports, "collect_folds", lambda *a, **k: pd.DataFrame({"commit": ["f" * 40]}))
    monkeypatch.setattr(exports, "build_tables", lambda *a, **k: tables)
    with pytest.raises(ValueError, match="partial B5 edition"):
        exports.build("B5")
    assert target.read_bytes() == before and not (target.parent / "archive").exists()


@pytest.mark.parametrize("width,dimensions", [(1, 1), (1, 2), (4, 2)])
def test_b6_batched_shuffles_match_independent_ridge_refits(width, dimensions):
    from decisionlift.evaluations.common import gains

    n_units, draws, seed = 8, 263, 123
    units = np.repeat(np.arange(n_units), width)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(len(units), dimensions))
    y = rng.normal(size=len(units))
    data = pd.DataFrame(dict(dataset_id=units, provider=np.tile(np.arange(width), n_units)))
    names = [f"x{i}" for i in range(dimensions)]
    properties = pd.concat([data, pd.DataFrame(x, columns=names)], axis=1)
    outcome = data.assign(headroom_share=y)
    args = dict(on=("dataset_id", "provider"), features=names, value="headroom_share")
    pred = gains.lodo_predictions(outcome, properties, **args)
    got = gains.lodo_evaluation(pred, outcome=outcome, properties=properties,
                                n_shuffles=draws, seed=seed, **args)

    # Independent reference, one standardised ridge fit per held-out dataset and permutation.
    def scalar_fit(values):
        prediction = np.empty_like(values)
        for held in range(n_units):
            train = units != held
            z = (x - x[train].mean(axis=0)) / x[train].std(axis=0)
            mean = values[train].mean()
            gram = z[train].T @ z[train] + np.eye(dimensions)
            coef = np.linalg.solve(gram, z[train].T @ (values[train] - mean))
            prediction[~train] = z[~train] @ coef + mean
        return prediction

    np.testing.assert_array_equal(pred.predicted, scalar_fit(y))
    order_rng = np.random.default_rng(seed)
    shuffled = np.stack([y.reshape(n_units, width)[order_rng.permutation(n_units)].ravel()
                         for _ in range(draws)])
    reference = np.stack([scalar_fit(s) for s in shuffled])
    np.testing.assert_array_equal(gains._lodo_fit(x, shuffled, units, 1.), reference)
    null = np.array([gains._lodo_score(p, s, 0.) for p, s in zip(reference, shuffled)])
    assert got["shuffles"] == draws == got["valid_rho_shuffles"]
    for column, observed, key in [(0, "spearman_rho", "shuffle_p_rho"), (1, "use_accuracy", "shuffle_p_accuracy")]:
        assert got[key] == (1 + (null[:, column] >= got[observed]).sum()) / (1 + draws)
