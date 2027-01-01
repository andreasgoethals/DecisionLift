"""The main comparisons pair arms exactly and never drop or repeat a dataset silently."""

import numpy as np
import pandas as pd
import pytest

from decisionlift.reporting import benchmark
from study import behaviour_links, label_budgets
from study import paired_effects as pe
from study.group_b_views import _paper_predictors

PREDICTORS = _paper_predictors()


def test_links_separate_task_families_and_give_each_dataset_one_vote():
    links = pd.DataFrame([
        ("a", "catboost", "stability", -.6), ("a", "linear", "stability", -.2),
        ("b", "linear", "stability", -.8), ("c", "linear", "stability", .6),
    ], columns=["dataset", "predictor", "axis", "B1"])
    links["B2"] = links["B3"] = links.B1
    tasks = pd.DataFrame({"dataset": list("abc"), "family": ["classification"] * 2 + ["regression"]})
    result = behaviour_links.property_links(links, tasks)
    points = result[result.start.eq("B1")].set_index("family")
    assert points.datasets.to_dict() == {"classification": 2, "regression": 1}
    assert points.rho.to_dict() == pytest.approx({"classification": -.6, "regression": .6})
    with pytest.raises(ValueError, match="task family"):
        behaviour_links.property_links(links, tasks.iloc[:-1])


def _gains(values):
    """`values[dataset][representation]` holds one gain, shifted by 0.01 per predictor."""
    return pd.DataFrame([
        dict(dataset_id=dataset, task_type="regression", model_id=model, representation=arm,
             raw_gain=gain + i / 100, baseline=.5)
        for dataset, arms in values.items() for arm, gain in arms.items()
        for i, model in enumerate(PREDICTORS)])


def test_replace_and_add_subtract_the_same_embedding():
    frozen = _gains({"a": {pe.ANSWERS: .1, pe.FROZEN: .3, pe.FROZEN_ANSWERS: .35},
                     "b": {pe.ANSWERS: .4, pe.FROZEN: .3, pe.FROZEN_ANSWERS: .31}})
    tuned = _gains({"a": {pe.ANSWERS: .1, pe.TUNED: .2, pe.TUNED_ANSWERS: .2},
                    "b": {pe.ANSWERS: .4, pe.TUNED: .5, pe.TUNED_ANSWERS: .6}})
    table = pe.replace_and_add(frozen, tuned).set_index(["embedding", "dataset_id"])
    assert table["replace"].tolist() == pytest.approx([-.2, .1, -.1, -.1])
    assert table["add"].tolist() == pytest.approx([.05, .01, 0, .1])
    counts = pe.summary(table.loc["tuned"].reset_index(), value="add")
    assert counts.improved.item() == 1 and counts.datasets.item() == 2  # No change is not a gain.
    paired = pe.paired_contrasts(frozen, tuned)
    checks = pe.predictor_sensitivity(paired)
    assert checks.datasets.eq(2).all() and len(checks) == 2 * (len(PREDICTORS) + 1)
    assert checks.loc[checks.embedding.eq("tuned"), "positive_and_worse"].eq(1).all()
    tuned.loc[tuned.representation.eq(pe.ANSWERS), "raw_gain"] += .001
    with pytest.raises(ValueError, match="same answer scores"):
        pe.paired_contrasts(frozen, tuned)


def test_sign_counts_use_strict_margins_and_one_vote_per_table():
    table = pd.DataFrame({"dataset_id": ["x", "y", "z"], "task_family": ["regression"] * 2 + ["classification"],
                          "embedding": "tuned", "replace": [-.02, -.01, -.02], "add": [.01, .02, .02]})
    rows = pe.margin_counts(table, (0, .01)).set_index(["family", "margin"])
    assert rows.loc[("regression", 0), "both"] == 2
    assert rows.loc[("regression", .01), ["addition_gains", "replacement_losses", "both"]].tolist() == [1, 1, 0]
    assert rows.loc[("classification", .01), "both"] == 1
    assert rows.loc[("regression", .01), "beats_both_references"] == 1
    stronger = table.assign(replace=[.01, .02, .03])
    comparison = pe.margin_counts(stronger, [0])
    assert comparison.addition_gains.sum() == 3 and comparison.beats_both_references.sum() == 0
    with pytest.raises(ValueError, match="one finite pair"):
        pe.margin_counts(pd.concat([table, table]), [0])
    with pytest.raises(ValueError, match="non-negative"):
        pe.margin_counts(table, [-.1])


def test_effects_reject_incomplete_repeated_and_unmatched_scores():
    good = _gains({"a": {pe.ANSWERS: .1, pe.FROZEN: .3}})
    assert len(pe.effect(good, pe.ANSWERS, pe.FROZEN)) == len(PREDICTORS)
    with pytest.raises(ValueError, match="Unpaired"):
        pe.effect(good.iloc[1:], pe.ANSWERS, pe.FROZEN)
    with pytest.raises(ValueError, match="complete predictor panel"):
        pe.effect(good[good.model_id.ne(PREDICTORS[0])], pe.ANSWERS, pe.FROZEN)
    with pytest.raises(ValueError, match="Repeated"):
        pe.effect(pd.concat([good, good.iloc[:1]]), pe.ANSWERS, pe.FROZEN)
    moved = good.assign(baseline=np.where(good.representation.eq(pe.FROZEN), .6, .5))
    with pytest.raises(ValueError, match="different structured baselines"):
        pe.effect(moved, pe.ANSWERS, pe.FROZEN)


def test_baseline_effects_require_complete_and_finite_arms():
    data = _gains({"a": {pe.ANSWERS: .1, pe.FROZEN: .05}})
    assert len(pe.over_structured(data)) == len(PREDICTORS)
    with pytest.raises(ValueError, match="complete predictor panel"):
        pe.over_structured(data.iloc[1:])
    with pytest.raises(ValueError, match="Repeated"):
        pe.over_structured(pd.concat([data, data.iloc[:1]]))
    with pytest.raises(ValueError, match="invalid"):
        pe.over_structured(data.assign(raw_gain=np.nan))
    with pytest.raises(ValueError, match="single task type"):
        pe.over_structured(data.assign(task_type=np.where(data.index == 0, "binary_classification", "regression")))


def test_budget_check_detects_whole_missing_cells_and_baselines_that_only_match_on_average():
    cfg = {"draws": [{"max_size": 64, "draws": 2}],
           "curves": {"main": {"datasets": ["a", "b"], "sizes": [32, 64]},
                      "extended": {"datasets": [], "sizes": []}}}
    draws = pd.DataFrame([
        dict(dataset_id=d, task_type="regression", model_id="p", representation=arm,
             raw_gain=.1, headroom_share=.2, training_size=size, baseline=.5, draw=i)
        for d in "ab" for size in (32, 64) for arm in [label_budgets.ANSWERS, *label_budgets.CONTROLS]
        for i in range(2)])

    def scores(data):
        return label_budgets.score_table(data, predictors=["p"], cfg=cfg)

    assert len(scores(draws)) == 2 * 2 * 4
    with pytest.raises(ValueError, match="planned dataset"):
        scores(draws[draws.dataset_id.eq("b")])
    with pytest.raises(ValueError, match="planned budget"):
        scores(draws[draws.dataset_id.eq("b") | draws.training_size.eq(32)])
    with pytest.raises(ValueError, match="planned budget"):
        scores(draws[draws.dataset_id.eq("b") | draws.draw.eq(0)])
    draws.loc[:1, "baseline"] = [.4, .6]
    with pytest.raises(ValueError, match="on each draw"):
        scores(draws)


def test_advantage_subtracts_the_default_control_at_the_same_budget():
    scores = pd.DataFrame([dict(dataset_id="a", task_type="regression", task_family="regression",
                                training_size=n, input=name, score=score)
                           for n, answer in ((32, .5), (64, .6))
                           for name, score in ((label_budgets.ANSWERS, answer), (label_budgets.REFERENCE, .4))])
    out = label_budgets.advantage_table(scores).set_index("training_size").advantage
    assert out.to_dict() == pytest.approx({32: .1, 64: .2})


@pytest.fixture
def small_study():
    """Three models on four datasets. Model x adds most on every dataset except c."""
    index = pd.MultiIndex.from_product([["a", "b", "c", "d"], ["p"]], names=["dataset", "predictor"])
    gains = pd.DataFrame([[3., 2, 1], [3, 2, 1], [1, 2, 3], [3, 2, 1]], index=index, columns=list("xyz"))
    axes = [dict(dataset=d, component=m, measure=measure, value=value)
            for d in "abcd" for measure, values in (("regression_rho", gains.loc[(d, "p")]),
                                                   ("stability", pd.Series([.3, .2, .1], index=list("xyz"))))
            for m, value in values.items()]
    return dict.fromkeys(behaviour_links.STARTS, gains), pd.DataFrame(axes)


def test_selection_rules_leave_the_target_dataset_out(small_study):
    table, gaps = behaviour_links.selection_rules(*small_study, top=1)
    share = table[table.start.eq("B1")].set_index("rule").share
    assert share["discrimination"] == 1  # The measure equals the gain in this example.
    assert share["other_datasets"] == .75  # On c the other three datasets mislead.
    assert share["stability"] == .25  # The smallest change wins, here model z.
    assert table.chance.eq(1 / 3).all() and table.choices.eq(4).all()
    assert gaps.metric.eq("R²").all() and gaps.uniform_mean_gap.eq(1.).all()
    mean = gaps[gaps.start.eq("B1")].set_index("rule").mean_gap
    assert mean.to_dict() == {"discrimination": 0., "other_datasets": .5, "stability": 1.5}


def test_selection_keeps_score_units_separate_and_counts_tied_choices(small_study):
    panels, axes = small_study
    axes.loc[axes.dataset.eq("c") & axes.measure.eq("regression_rho"), "measure"] = "binary_auc"
    axes.loc[axes.dataset.eq("a") & axes.measure.eq("stability"), "value"] = .1
    _, gaps = behaviour_links.selection_rules(panels, axes)
    part = gaps[gaps.start.eq("B3") & gaps.rule.eq("stability")].set_index("metric")
    assert part.datasets.to_dict() == {"AUC": 1, "R²": 3}
    assert part.mean_gap.to_dict() == pytest.approx({"AUC": 0., "R²": 5 / 3})
    assert part.median_gap.to_dict() == {"AUC": 0., "R²": 2.}
    axes.loc[axes.dataset.eq("a") & axes.component.eq("x") & axes.measure.eq("regression_rho"),
             "measure"] = "binary_auc"
    with pytest.raises(ValueError, match="different discrimination"):
        behaviour_links.selection_rules(panels, axes)


def test_fixed_choice_hindsight_uses_the_same_place_credit(small_study):
    panels, axes = small_study
    counts = behaviour_links.fixed_model_hits(panels["B3"]).set_index("model")
    assert counts["first"].to_dict() == {"x": 3, "y": 0, "z": 1}
    tied = panels["B3"] * 0.
    fixed = behaviour_links.fixed_model_hits(tied)
    assert np.allclose(fixed["first"], 4 / 3)
    rules, _ = behaviour_links.selection_rules(dict.fromkeys(panels, tied), axes)
    assert np.allclose(rules["first"], 4 / 3)
    tied.iloc[2, 0] = np.nan
    with pytest.raises(ValueError, match="complete"):
        behaviour_links.fixed_model_hits(tied)


def test_cutoff_ties_preserve_the_number_of_available_places(small_study):
    panels, axes = small_study
    tied = {name: data * 0 for name, data in panels.items()}
    for top in (1, 2, 4):
        rules, gaps = behaviour_links.selection_rules(tied, axes, top=top)
        assert gaps.mean_gap.eq(0.).all()
        assert np.allclose(rules.share, min(1., top / 3))
        assert np.allclose(rules.chance, rules.share)
    panels["B3"] = panels["B3"].iloc[1:]
    with pytest.raises(ValueError, match="complete models"):
        behaviour_links.selection_rules(panels, axes)


def test_selection_rules_require_every_model(small_study):
    panels, axes = small_study
    axes = axes.drop(index=axes.index[axes.measure.eq("stability")][0])
    with pytest.raises(ValueError, match="needs every model"):
        behaviour_links.selection_rules(panels, axes)
    assert all(t.empty for t in behaviour_links.selection_rules({}, axes))  # No complete comparison, no result.


def test_lift_sensitivity_keeps_the_same_datasets_and_does_not_change_the_release():
    board = pd.DataFrame([dict(component="p", datasets=2, utility=.25, tar_gain_share=7),
                          dict(component="q", datasets=1, utility=np.nan, tar_gain_share=-3)])
    pairs = pd.DataFrame([dict(component="p", dataset=d, predictor=p, gain=g)
                          for d, a, b in [("a", -.4, .6), ("b", .3, .5), ("c", np.nan, 1.)]
                          for p, g in (("linear", a), ("tree", b))])
    data = {"_sources": {"headline": {"strong_predictors": ["linear", "tree"]}},
            "leaderboard": board, "paired_gains": pairs}
    result = benchmark.leaderboard_view(data)
    assert result.loc[0, "utility"] == .25
    assert result.loc[0, "lift_without_linear"] == pytest.approx(.55)
    assert result.loc[0, "median_dataset_lift"] == pytest.approx(.25)
    assert result.loc[1, ["median_dataset_lift", "lift_without_linear"]].isna().all()
    assert "tar_gain_share" in board and "tar_gain_share" not in result
    assert "lift_without_linear" not in board
    pairs.loc[0, "gain"] = .9
    assert benchmark.leaderboard_view(data).lift_without_linear.isna().all()


def test_leaderboard_section_draws_only_the_leaderboard(monkeypatch):
    fakes = dict(labels={}, measured=dict.fromkeys(("utility", "cost", "matrix", "axes"), True), cost_metric=None,
                 gain_after_tuning=None, leaderboard_figure=(None, "leaderboard", "Caption."), _large_loss_note="")
    for name, value in fakes.items():
        monkeypatch.setattr(benchmark, name, lambda *args, _value=value, **kwargs: _value)
    summaries = {"leaderboard": pd.DataFrame(), "behaviour": pd.DataFrame(), "_sources": {"headline": {"status": ""}}}
    assert [name for _, name, _ in benchmark.figures(summaries, section="leaderboard")] == ["leaderboard"]
    with pytest.raises(ValueError):
        list(benchmark.figures({}, section="unknown"))
