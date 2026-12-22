"""Transfer to unseen datasets, with and without a single-field omission."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from study.acquisition_levels import LEVEL_TABLES, _ridge, acquisition_levels


@pytest.fixture
def panel():
    props, fields, gains, columns = [], [], [], []
    for i, count in enumerate([2, 3, 3, 2, 4, 1]):
        dataset_id = f"D{i}"
        task = "regression" if i % 2 else "binary_classification"
        props.append(dict(dataset_id=dataset_id, task_type=task, n_text_fields=count,
                          log10_median_text_chars=1 + i * 0.1, missing_text_share=0.1,
                          repeated_text_share=0.2, decision_redundancy_r2=i))
        if count > 1:
            for j in range(count):
                fields.append(dict(dataset_id=dataset_id, text_column=j, column_name=f"field{j}",
                                   log10_median_text_chars=1 + j, missing_text_share=0.1,
                                   repeated_text_share=0.2))
        for predictor in ["predictor1", "predictor2"]:
            for provider, sign in [("forward", 1), ("reverse", -1)]:
                ids = dict(dataset_id=dataset_id, task_type=task, model_id=predictor, folds=5)
                for view in ["joint", "both"]:
                    gain = (0.03 if view == "joint" else 0.02) * sign * i
                    gains.append(dict(**ids, representation=f"decision/{view}/{provider}",
                                      raw_gain=gain, headroom=0.5, headroom_share=gain / 0.5))
                if count > 1:
                    for j in range(count):
                        columns.append(dict(**ids, provider=provider, text_column=j,
                                            importance=(j + 1) * 0.01 * sign))
    return (dict(properties=pd.DataFrame(props), column_importance=pd.DataFrame(columns),
                 dataset_gains=pd.DataFrame(gains)), pd.DataFrame(fields))


def test_unseen_table_order_is_evaluated_under_one_shared_fit_per_pair(panel):
    frames, fields = panel
    result = acquisition_levels(frames, field_profiles=fields)
    assert tuple(result) == LEVEL_TABLES
    forecast, scores = result["dataset_forecasts"], result["dataset_evaluation"]
    assert len(forecast) == len(scores) == 6 * 2 * 2 * 2 * 3
    # The LODO means are mechanically inversely ordered. Two held-out tables
    # compared with the same fit have tied means, worth exactly half a win.
    means = forecast.query("strategy == 'mean' and provider == 'forward' and view == 'joint'")
    assert means.predicted.is_monotonic_decreasing
    assert scores.n_pairs.eq(5).all()
    assert scores.within_family_pairs.eq(2).all()
    assert scores.query("strategy == 'length'").within_family_accuracy.eq(1).all()
    assert scores.query("strategy == 'mean'").within_family_accuracy.eq(0.5).all()
    assert scores.query("strategy == 'mean'").pair_accuracy.eq(0.5).all()
    assert scores.query("strategy == 'length'").pair_accuracy.eq(1).all()
    assert scores.query("strategy == 'length'").absolute_error.mean() < 0.03


def test_neither_outcomes_nor_post_call_descriptors_leak_into_forecasts(panel):
    frames, fields = panel
    expected = acquisition_levels(frames, field_profiles=fields)
    frames["properties"]["decision_redundancy_r2"] = np.nan
    frames["properties"]["a1_consensus_agreement"] = 1.0
    gains = frames["dataset_gains"]
    held = gains.dataset_id.eq("D2") & gains.representation.str.endswith("/forward")
    gains.loc[held, ["raw_gain", "headroom_share"]] = [-10.0, -20.0]
    columns = frames["column_importance"]
    changed = columns.dataset_id.eq("D2") & columns.provider.eq("forward")
    columns.loc[changed, "importance"] *= -1
    result = acquisition_levels(frames, field_profiles=fields)
    for table, estimate in [("dataset_forecasts", "predicted"), ("column_forecasts", "priority")]:
        data = result[table]
        protected = data.dataset_id.eq("D2") | data.provider.eq("reverse")
        pd.testing.assert_series_equal(data.loc[protected, estimate],
                                       expected[table].loc[protected, estimate])
        assert not data.loc[~protected, estimate].equals(expected[table].loc[~protected, estimate])


def test_column_rank_training_exact_random_loss_and_ties(panel):
    frames, fields = panel
    scores = acquisition_levels(frames, field_profiles=fields)["column_evaluation"]
    assert len(scores) == 5 * 2 * 2 * 3
    assert "D5" not in set(scores.dataset_id)
    assert scores.query("strategy == 'ridge'").regret.eq(0).all()
    random = scores.query("strategy == 'random' and provider == 'reverse' and dataset_id == 'D4'")
    np.testing.assert_allclose(random.loss, -0.025)
    np.testing.assert_allclose(random.regret, 0.015)
    assert random.pair_accuracy.eq(0.5).all()
    assert random.n_pairs.eq(6).all()
    fields.loc[fields.dataset_id.eq("D4"), "log10_median_text_chars"] = 1
    result = acquisition_levels(frames, field_profiles=fields.sample(frac=1, random_state=10))
    ties = result["column_evaluation"].query("dataset_id == 'D4'")
    np.testing.assert_allclose(ties.regret, 0.015)
    assert ties.pair_accuracy.eq(0.5).all()
    assert (result["column_forecasts"].column_name
            == "field" + result["column_forecasts"].text_column.astype(str)).all()


def test_each_training_dataset_has_one_vote_even_with_more_fields():
    x = np.array([[0., 0.], [1., 0.], [3., 1.]])
    y = np.array([[-1., 2.], [0., 1.], [5., 3.]])
    train = np.array([True, True, False])
    expected = _ridge(x, y, train, np.ones(3), 1.0)
    rows = np.array([0, 0, 0, 1, 2])
    actual = _ridge(x[rows], y[rows], train[rows], np.array([1/3, 1/3, 1/3, 1, 1]), 1.0)
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize(("frame", "field", "value"), [
    ("dataset_gains", "headroom_share", np.nan), ("dataset_gains", "headroom", 0.0),
    ("dataset_gains", "raw_gain", 1.0), ("dataset_gains", "task_type", "regression"),
    ("column_importance", "importance", np.inf), ("column_importance", "folds", 4),
    ("properties", "missing_text_share", 1.2), ("properties", "n_text_fields", 1.5),
])
def test_invalid_targets_or_inputs_are_never_silently_removed(panel, frame, field, value):
    frames, fields = panel
    if field == "n_text_fields":
        frames[frame][field] = frames[frame][field].astype(float)
    frames[frame].loc[0, field] = value
    with pytest.raises(ValueError):
        acquisition_levels(frames, field_profiles=fields)


@pytest.mark.parametrize("frame", ["dataset_gains", "column_importance"])
def test_incomplete_or_duplicate_grid_rejected(panel, frame):
    frames, fields = panel
    initial = frames[frame]
    for broken in (initial.iloc[1:], pd.concat([initial, initial.iloc[[0]]])):
        frames[frame] = broken
        with pytest.raises(ValueError):
            acquisition_levels(frames, field_profiles=fields)
