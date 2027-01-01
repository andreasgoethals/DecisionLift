"""Descriptive label requirements use complete grids and never infer missing measurements."""

import numpy as np
import pandas as pd
import pytest

from study import label_budgets as lb


def test_classification_tail_keeps_the_denominator_and_does_not_change_auc():
    fits = pd.DataFrame(dict(model_id="linear", dataset_id="one", feature_set="both", training_size=32,
                             metric=["log_loss"] * 4 + ["roc_auc"], value=[30., .5, 5., np.nan, .8]))
    original = fits.copy()
    row, = lb.classification_tail(fits).to_dict("records")
    assert row["fits"] == 3 and row["flagged"] == 1 and row["median_loss"] == 5.
    assert row["maximum_loss"] == 30.
    pd.testing.assert_frame_equal(original, fits)


def test_regression_flag_counts_all_measured_fits_and_never_mutates_scores():
    folds = pd.DataFrame(dict(model_id="linear", dataset_id="one", feature_set="both", training_size=64,
                              metric=["r2"] * 5 + ["other"], value=[-11246., -99., .2, .4, np.nan, -200.]))
    original = folds.copy()
    groups, extreme = lb.regression_tail(folds)
    assert extreme.index.tolist() == [0]
    assert groups.fits.tolist() == [4] and groups.flagged.tolist() == [1]
    assert groups.median_r2.iloc[0] == pytest.approx((-99 + .2) / 2)
    assert groups.minimum_r2.iloc[0] == -11246.
    pd.testing.assert_frame_equal(original, folds)


def test_flat_curves_do_not_imply_savings_and_ties_are_stable():
    out = lb.compare_budgets([.7995, .8, .8], [.8, .8, .8], [32, 64, 128])
    assert out["answer_budget"] == out["control_budget"] == 32
    assert out["label_saving"] == 0
    assert out["crossover_status"] == "Control never behind"
    assert np.isnan(out["crossover_budget"])


def test_sustained_crossing_and_misses():
    sizes = [32, 64, 128, 256]
    out = lb.compare_budgets([.80, .76, .83, .82], [.70, .79, .79, .82], sizes)
    assert out["answer_budget"] == 128
    assert out["control_budget"] == out["crossover_budget"] == 256
    assert out["label_saving"] == .5
    miss = lb.compare_budgets([.6] * 4, [.70, .76, .82, .81], sizes)
    assert np.isnan(miss["answer_budget"]) and np.isnan(miss["label_saving"])
    more = lb.compare_budgets([.7, .74, .79, .85], [.8] * 4, sizes)
    assert more["label_saving"] < 0
    assert more["crossover_status"] == "Answers ahead at last budget"
    with pytest.raises(ValueError):
        lb.compare_budgets([.7] * 4, [.8, np.nan, .8, .7], sizes)
    with pytest.raises(ValueError):
        lb.compare_budgets([.7] * 2, [.8, .8], [32, 32])


def test_withdrawn_and_incomplete_curves_are_counted(monkeypatch):
    cfg = {"curves": {"main": {"sizes": [32, 64]}}, "draws": [{"max_size": 64, "draws": 2}]}
    rows = pd.DataFrame([
        dict(dataset_id=d, task_type=task, model_id=m, representation=r, training_size=n, draw=i,
             baseline=.6, raw_gain=.2, headroom_share=.5)
        for d, task in (("x", "regression"), ("y", "binary_classification"))
        for m in ("linear", "tree")
        if (d, m) != ("x", "linear")
        for r in [lb.ANSWERS, *lb.CONTROLS] for n in (32, 64) for i in range(2)
        if (d, m, r, n, i) != ("y", "tree", lb.ANSWERS, 32, 1)
    ])
    monkeypatch.setattr(lb, "size_draw_gains", lambda head, roster: rows)
    b = lb.budget_comparisons(rows, roster=("model",), cfg=cfg)
    assert len(b) == 8 and b.complete.sum() == 4
    s = lb.budget_summary(b)
    assert s.same_budget.sum() == 4 and s.incomplete.sum() == 4


def test_matched_advantage_uses_direct_pairs_equal_predictor_weights_and_all_draws():
    cfg = {"curves": {"main": {"sizes": [32, 64]}}, "draws": [{"max_size": 64, "draws": 2}]}
    rows = pd.DataFrame([
        dict(dataset_id="x", task_type="regression", model_id=m, representation=r, training_size=n,
             draw=i, baseline=.65, raw_gain=(i + 1) * (1 if m == "linear" else 3) * .02 if r == lb.ANSWERS else .01,
             headroom_share=.1)
        for m in ("linear", "tree")
        for r in [lb.ANSWERS, *lb.CONTROLS] for n in (32, 64) for i in range(2)
    ])
    result = lb.matched_advantage(rows, predictors=("linear", "tree"), cfg=cfg)
    assert len(result) == 4 and result.task_family.eq("regression").all()
    assert result.advantage.tolist() == pytest.approx([.05] * 4)
    assert lb.matched_advantage(rows.iloc[1:], predictors=("linear", "tree"), cfg=cfg).empty
    assert lb.matched_advantage(rows, predictors=("linear", "tree", "unseen"), cfg=cfg).empty
    assert lb.matched_advantage(rows, predictors=("tree",), cfg=cfg).advantage.tolist() == pytest.approx([.08] * 4)
    other = rows.assign(dataset_id="y", task_type="binary_classification", raw_gain=rows.raw_gain * 2)
    mixed = pd.concat([rows, other], ignore_index=True)
    full = lb.matched_advantage(mixed, predictors=("linear", "tree"), cfg=cfg)
    check = lb.predictor_sensitivity(mixed, full, predictors=("linear", "tree"), cfg=cfg)
    assert len(check) == 8 and check.datasets.eq(1).all()
    for family, scale in (("classification", 2), ("regression", 1)):
        subset = check[check.task_family.eq(family)]
        assert subset.all_predictors.tolist() == pytest.approx([scale * .05] * 4)
        assert subset.without_linear.tolist() == pytest.approx([scale * .08] * 4)
    assert lb.predictor_sensitivity(mixed, full, predictors=("tree",), cfg=cfg).empty
    with pytest.raises(ValueError, match="same cells"):
        lb.predictor_sensitivity(mixed, full.iloc[1:], predictors=("linear", "tree"), cfg=cfg)
