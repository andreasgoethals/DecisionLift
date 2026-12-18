"""Sparse Group B views keep missing models, encoders and rule inputs distinct."""
import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

from decisionlift.evaluations.common import features, gains  # noqa: E402
from study import group_b_views as views  # noqa: E402
from study.notebook_views import group_b, group_b_synthesis, when_text_helps  # noqa: E402


def _gains():
    return pd.DataFrame([dict(dataset_id="d", model_id=model, task_type="regression",
                              representation=f"decision/both/{provider}", family="decision", raw_gain=gain)
                         for model in ("p", "q") for provider, gain in (("x", .1), ("y", .3))])


def test_rank_panels_exclude_incomplete_nonfinite_and_duplicate_cells():
    data = _gains()
    data.loc[0, "raw_gain"] = np.inf
    per, summary = views.model_ranks(data, roster=["x", "y"], n_boot=10)
    assert per.predictors.eq(1).all() and summary.provider.tolist() == ["y", "x"]
    assert views.predictor_rank_agreement(data, roster=["x", "y"]).empty
    one = views.predictor_rank_agreement(data.iloc[2:], roster=["x", "y"])
    assert not list(group_b.predictor_rank_agreement(one, name="b", what="Test"))
    with pytest.raises(ValueError, match="Duplicate"):
        views.model_ranks(pd.concat([data, data.iloc[[2]]]), roster=["x", "y"])
    data.loc[3, "raw_gain"] = np.nan
    for frame in (data, data.iloc[[1, 2]], pd.DataFrame()):
        per, summary = views.model_ranks(frame, roster=["x", "y"])
        assert per.empty and "rank" in per
        assert summary.empty and "mean_rank" in summary
        agreement = views.predictor_rank_agreement(frame, roster=["x", "y"])
        assert agreement.empty and "tau_b" in agreement


@pytest.mark.parametrize("feature_set,family,default", [
    (features.DECISION_PLUS_EMBEDDING, "decision+frozen", "e5_small_v2"),
    (features.TAR_PLUS_DECISION, "decision+tar", "e5_small_v2_tar"),
])
def test_combined_encoders_never_share_a_median(feature_set, family, default):
    rows = [dict(dataset_id="d", task_type="regression", model_id="p", split_id="s", checkpoint_id="c",
                 outer_fold=0, provider=p, feature_set=feature_set, encoder=e, n_train=1000, value=v + off)
            for e, off in ((default, 0), ("extra", 10)) for p, v in (("x", 1), ("y", 3))]
    head = pd.DataFrame(rows).assign(representation=[gains.representation(r) for r in rows])
    expected = {f"{family}/both/median": 2, f"{family}/both/extra/median": 12}
    assert "extra" in group_b._label(f"{family}/both/extra/median")
    median = views.median_fold_scores(head, family=family, roster=["x", "y"])
    assert median.set_index("representation").value.to_dict() == expected
    widths = views.arm_widths(head.assign(metric="columns.representation"), roster=["x", "y"])
    costs = views.compute_costs(head.assign(metric="seconds.fit"), roster=["x", "y"])
    for arm, value in expected.items():
        assert widths.set_index("representation").loc[arm, "columns"] == value
        assert costs.set_index("representation").loc[arm, "fit_hours_per_1000_rows"] == pytest.approx(value / 3600)


@pytest.mark.parametrize("models", [1, 3, 4, 5])
def test_small_predictor_panels_label_the_lowest_visible_axes(models):
    predictors = [*group_b.PREDICTORS, "additional"][:models]
    data = pd.DataFrame([dict(curve="main", task_family="regression", representation="decision/both/median",
                              model_id=p, training_size=32, pooled=.2, ci_low=.1, ci_high=.3) for p in predictors])
    fig, _, _ = next(group_b.size_curves_by_predictor(data, name="b", what="Test", family="regression"))
    try:
        fig.canvas.draw()
        active = [ax for ax in fig.axes if ax.axison]
        assert len(active) == models
        assert all(ax.get_xlabel() and ax.get_xticklabels() for ax in active[-4:])
    finally:
        plt.close(fig)


def test_synthesis_keeps_declared_moderators_and_distinguishes_test_label_use():
    shares = pd.DataFrame({"value": [.2]})
    properties = ["a1_consensus_agreement", "baseline_headroom", "decision_redundancy_r2", "log10_median_text_chars"]
    assoc = pd.DataFrame([dict(representation="decision/both/median", task_family="all", outcome="headroom_share",
                               property=p, spearman_rho=.2, q_value_bh=.08, role="primary") for p in properties])
    fig, _, caption = next(group_b_synthesis.where_text_helps(shares, assoc, name="b", what="Test"))
    try:
        ticks = fig.axes[0].get_yticklabels()
        assert {t.get_text() for t in ticks} == {when_text_helps.PROPERTY_LABELS[p] for p in properties}
        assert all(t.get_fontweight() == "bold" for t in ticks) and "test labels" in caption
    finally:
        plt.close(fig)


def test_extra_columns_subtract_the_matched_baseline_before_pooling():
    rows = pd.DataFrame([
        dict(dataset_id="d", model_id="linear", outer_fold=k, split_id="s", feature_set=arm,
             provider="x", metric="columns.representation", value=value)
        for k, (baseline, augmented) in enumerate([(10, 110), (50, 51), (70, 71)])
        for arm, value in [("non_text", baseline), ("non_text_plus_joint", augmented)]
    ])
    by_arm = views.arm_widths(rows, roster=["x"], incremental=True).set_index("representation")["columns"]
    assert by_arm["decision/joint/x"] == 1
    assert by_arm["baseline"] == 0
    rows.loc[0, "split_id"] = "elsewhere"
    with pytest.raises(ValueError, match="matching structured baseline"):
        views.arm_widths(rows, roster=["x"], incremental=True)


def test_lodo_draws_predictions_without_inventing_regrets_on_tiny_cohorts():
    predictions = pd.DataFrame([dict(input_set="label_free", model_id=group_b.PREDICTORS[0],
                                     actual=.1, predicted=.2, outcome="headroom_share")])
    summary = predictions.assign(status="too_few_datasets")
    fig, _, caption = next(when_text_helps.lodo(predictions, summary, name="b", what="Test"))
    try:
        assert len(fig.axes) == 1 and "Agreement" in fig.axes[0].get_title(loc="left")
        assert "Regret estimates are unavailable." in caption
    finally:
        plt.close(fig)
