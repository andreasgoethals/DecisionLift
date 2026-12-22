"""Numerical checks for the study's paired answers and forecasting views."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from decisionlift.reporting import benchmark, style
from study import group_b_views as views
from study.notebook_views import representation_views


@pytest.mark.parametrize("phase,arm,augmented", [
    ("B2", "frozen/e5_small_v2/per_column32", "decision+frozen/both/median"),
    ("B3", "tar/e5_small_v2_tar/per_column32", "decision+tar/both/median"),
])
def test_additive_gains_preserve_losses_and_pair_predictors(phase, arm, augmented):
    gains = pd.DataFrame([
        ("catboost", arm, .003), ("linear", augmented, .04),
        ("catboost", augmented, -.01), ("linear", arm, .01),
        ("causilo_1_5", arm, .003),
    ], columns=["model_id", "representation", "raw_gain"]).assign(
        task_type="regression", dataset_id="REG_TEXT_BOOK_READABILITY", baseline=.99)
    matched = views.answer_increments(gains, phase)
    assert matched.set_index("model_id").increment.to_dict() == pytest.approx({"linear": .03, "catboost": -.013})
    assert views.answer_increments(gains[gains.representation.eq(arm)], phase).empty
    gains.loc[0, "baseline"] = .9
    with pytest.raises(ValueError, match="structured baseline"):
        views.answer_increments(gains, phase)


def test_native_decisions_only_report_complete_model_rosters():
    roster = ("first", "second")
    panel = pd.DataFrame([
        (d, t, m, p, .70, .70 + gain, gain)
        for d, t in (("REG_TEXT_BOOK_PRICE", "regression"), ("BIN_TEXT_FAKE_JOB_POSTING", "binary_classification"))
        for m in ("ag_mm", "tabstar", "contexttab")
        for p, gain in zip(roster, [-.04, .02])
    ], columns=["dataset_id", "task_type", "model_id", "provider", "baseline", "score", "gain"])
    result = views.native_answer_increments(panel, roster=roster)
    assert result.increment.tolist() == pytest.approx([-.01] * 6)
    assert len(views.native_answer_increments(panel.iloc[1:], roster=roster)) == 5
    with pytest.raises(ValueError, match="Duplicate native"):
        views.native_answer_increments(pd.concat([panel, panel]), roster=roster)
    with matplotlib.rc_context():
        style.apply()
        (fig, stem, _), = representation_views.answer_increments(result, "B4")
        try:
            fig.canvas.draw()
            assert stem == "b4_added_to_native"
            assert len(fig.axes) == 4
            assert all(len(ax.patches) == 3 for ax in fig.axes[::2])
        finally:
            plt.close(fig)


def test_row_difference_does_not_compare_unmatched_extremes_or_combined_inputs():
    data = pd.DataFrame([
        ("a", "catboost", "0", .09), ("a", "catboost", "3", .12),
        ("b", "linear", "0", .5), ("b", "catboost", "3", .1),
    ], columns=["dataset", "model", "cohort", "benefit"]).assign(
        task="binary_classification", features="non_text_plus_both", axis="baseline_entropy")
    combined = data.assign(features="non_text_plus_tar_plus_both", benefit=.9)
    row, = views.matched_row_extremes(pd.concat([data, combined])).to_dict("records")
    assert (row["dataset_id"], row["model_id"]) == ("a", "catboost")
    assert row["high_minus_low"] == pytest.approx(.03)


def test_field_votes_require_a_complete_positive_untied_comparison():
    rows = pd.DataFrame([
        (m, f, p, importance) for m, fields in [
            ("catboost", (.1, .2)), ("linear", (.1, .1)), ("tabpfn_3_5", (-.3, -.2)),
            ("causilo_1_5", (.2, .4))]
        for f, importance in enumerate(fields) for p in ("a", "b")
    ], columns=["model_id", "text_column", "provider", "importance"]).assign(dataset_id="a", task_type="regression")
    result = views.column_refits(rows.iloc[:-1], roster=("a", "b")).set_index("text_column")
    assert result.compared_predictors.to_dict() == {0: 3, 1: 3}
    assert result.leading_predictors.to_dict() == {0: 0, 1: 1}


def test_length_reference_excludes_test_dataset_and_other_predictors():
    predictions = pd.DataFrame([
        ("a", "linear", .7, .8), ("b", "linear", .5, .6), ("c", "linear", .1, .2),
        ("a", "catboost", .9, .8),
    ], columns=["dataset_id", "model_id", "actual", "predicted"]).assign(input_set="pre_extraction", outcome="headroom_share")
    result = views.length_reference(predictions).set_index("dataset_id")
    assert result.other_mean.to_dict() == pytest.approx({"a": .3, "b": .4, "c": .6})
    assert result.mean_error.to_dict() == pytest.approx({"a": .4, "b": .1, "c": .5})


def test_cost_panel_reports_separate_b3_changes_or_omits_incomplete_roster():
    tables = {"models": pd.DataFrame([dict(component="dm", kind="decision", revision="v1")]),
              "_sources": {"headline": {"strong_predictors": ["linear"]},
                           "datasets": [{"id": name} for name in ["a", "b", "c"]],
                           "answer_reporting": {"reference": {"dm": "v1"}}}}
    scores = []
    for dataset, metric, delta in [("a", "roc_auc", .02), ("b", "roc_auc_ovr_macro", -.01), ("c", "r2", -.1)]:
        keys = dict(dataset=dataset, predictor="linear", status="ok", metric=metric, evaluation="B3")
        scores.extend([
            dict(keys, arm="non_text_plus_tar", component="e5_small_v2_tar", variant="per_column/32", value=.7),
            dict(keys, arm="non_text_plus_tar_plus_both", component="dm", value=.7 + delta,
                 variant="encoder-e5_small_v2_tar+per_column/32"),
        ])
    tables["per_dataset"] = pd.DataFrame(scores)
    row, = benchmark.gain_after_tuning(tables).to_dict("records")
    assert row["classification"] == pytest.approx(.005)
    assert row["regression"] == pytest.approx(-.1)
    tables["per_dataset"] = pd.DataFrame(scores[:-1])
    assert benchmark.gain_after_tuning(tables).empty
