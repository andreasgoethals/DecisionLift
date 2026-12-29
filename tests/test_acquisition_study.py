from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from decisionlift.evaluations.common.acquisition import TrainingPanel, predict_benefit, quintiles
from decisionlift.evaluations.common.endpoints import HEADLINES
from study import acquisition_study as study
from study.acquisition_data import FOLDS, VIEWS, Panel, open_arrays, prepare_arrays
from study.acquisition_policies import replay_dataset, summarise

IDS = ("tableA", "tableB", "tableC")
PROVIDERS = ("a", "b")


def test_regression_avoids_pseudoreplication_and_test_leakage():
    x = np.arange(10.).reshape(-1, 1)
    panels = [TrainingPanel("a", x, x[:, 0]), TrainingPanel("b", x, -x[:, 0])]
    repeat = [panels[0], TrainingPanel("b", np.tile(x, (15, 1)), np.tile(-x[:, 0], 15))]
    with threadpool_limits(limits=1):
        a = predict_benefit(panels, "target", x, seed=2)
        b = predict_benefit(repeat, "target", x, seed=2,
                            unweighted_estimator=("alternative", lambda x, y, test: test[:, 0]))
        assert np.allclose(a["ridge"], b["ridge"])
        assert np.array_equal(b["alternative"], x[:, 0])
        assert not np.allclose(b["ridge_row_weight"], b["ridge"])
        with pytest.raises(ValueError, match="excluding the target"):
            predict_benefit(panels, "a", x, seed=2)
        with pytest.raises(ValueError, match="distinct"):
            predict_benefit(panels + panels, "target", x, seed=2)


def test_quintiles_ignore_free_rows_and_average_ties():
    x = np.array([3, 0, 0, 0])
    y = np.array([100., 1., 2., 3.])
    assert np.allclose(quintiles(x, y, x < 3), 2)
    assert np.isclose(np.mean(quintiles(x, y, x >= 0)), y.mean())
    assert len(quintiles(x, y, x < 0)) == 0


def _example(task):
    endpoints, parts = [], {}
    n = 20
    i = np.arange(n)
    for d in IDS:
        parts[d] = []
        for f in FOLDS:
            y = i.astype(float) if task == "regression" else i % 2
            base = np.full(n, y.mean()) if task == "regression" else np.full((n, 2), 0.5)
            aug = y.copy() if task == "regression" else np.eye(2)[y]
            info = dict(phase="B1", task_type=task, dataset_id=d, model_id="linear",
                        outer_fold=f, metric=HEADLINES[task], split_id="split")
            baseline = 0 if task == "regression" else 0.5
            endpoints.append(dict(**info, feature_set="non_text", provider=None,
                                  recipe_id="base", value=baseline))
            for view in VIEWS:
                for p in PROVIDERS:
                    endpoints.append(dict(**info, feature_set=f"non_text_plus_{view}", provider=p,
                                          recipe_id=view+p, value=1.))
                    keys = i[:, None] if view == "joint" else np.column_stack((i, i + 20))
                    parts[d].append(SimpleNamespace(
                        dataset_id=d, fold=f, task_type=task, view=view, predictor="linear",
                        provider=p, baseline=base, augmented=aug, y=y, positive_index=1,
                        variance=5, recipe_id=view+p, baseline_recipe_id="base", split_id="split",
                        length=i, features=np.column_stack((i, 1 / (i + 1))), row_ids=i + f*n,
                        keys=keys, training_keys=np.array([0, 1, 20, 21])))
    panel = Panel.from_export({"folds": pd.DataFrame(endpoints)}, {"sha256": "example"},
                              providers=PROVIDERS, models=["linear"], datasets=dict.fromkeys(IDS, task))
    return panel, parts


@pytest.mark.parametrize("task", ["regression", "binary_classification"])
def test_complete_replay_and_transfer(tmp_path, task):
    panel, parts = _example(task)
    for dataset in IDS:
        data = prepare_arrays(panel, dataset, parts[dataset])
        assert len(data["target_joint_0"]) == 5 * 18
        np.savez(tmp_path / f"{dataset}.npz", **data)
    with threadpool_limits(limits=1):
        results = replay_dataset(panel, IDS[0], tmp_path)
    study.validate(panel, IDS[0], results)
    prior = {k: v.loc[~v.strategy.isin(["ridge_rank", "coverage"])].copy() for k, v in results.items()}
    with threadpool_limits(limits=1):
        extended = replay_dataset(panel, IDS[0], tmp_path, prior=prior)
    study.validate(panel, IDS[0], extended)
    for k in results:
        pd.testing.assert_frame_equal(
            results[k].sort_values(list(results[k])).reset_index(drop=True),
            extended[k].sort_values(list(extended[k])).reset_index(drop=True),
        )
    curves = results["budget_folds"]
    assert {"coverage", "ridge_rank"} <= set(curves.strategy)
    assert curves.query("budget == 0").augmented_rows.eq(2).all()
    assert curves.query("budget == 100").score.eq(1).all()
    assert curves.query("strategy == 'random'").draws.eq(100).all()
    assert curves.strategy.eq("uncertainty").any() == (task != "regression")
    assert curves.query("view == 'both'").full_requests.eq(36).all()
    assert curves.query("view == 'joint'").full_requests.eq(18).all()
    assert curves.training_requests.eq(4).all()
    assert results["ranking_folds"].eligible_rows.eq(18).all()
    tables = summarise(curves, results["ranking_folds"])
    from study.notebook_views.acquisition import predictor_table

    by_model = predictor_table(results)
    assert list(by_model.model_id) == ["linear"]
    assert np.allclose(by_model.selected_gain - by_model.random_gain, by_model.over_random)
    missing = curves.query("budget == 25 and strategy == 'random' and view == 'joint'").index[0]
    with pytest.raises(ValueError, match="Incomplete paired"):
        predictor_table({"budget_folds": curves.drop(index=missing)})
    s = tables["budget_summary"]
    assert np.allclose(s.new_gain + s.cache_gain, s.gain)
    assert np.allclose(s.query("strategy == 'coverage'").over_coverage, 0)
    assert np.allclose(s.query("budget == 100").new_gain_retained, 1)
    assert s.query("strategy == 'random'").over_random.eq(0.).all()
    assert np.allclose(s.query("budget == 100").gain_retained, 1.)
    with pytest.raises(ValueError, match="incomplete budget grid"):
        study.validate(panel, IDS[0], {**results, "budget_folds": curves.iloc[:-1]})
    with pytest.raises(ValueError, match="Full replay"):
        study.validate(panel, IDS[0], {**results, "budget_folds": curves.assign(baseline=9.)})
    curves.loc[curves.budget.eq(25), "spent"] += 500
    with pytest.raises(ValueError, match="invalid budget"):
        study.validate(panel, IDS[0], results)
    wrong = Panel(panel.datasets, panel.models, panel.providers, panel.endpoints, "other")
    with pytest.raises(ValueError, match="stale"):
        open_arrays(tmp_path, wrong, IDS[0])


def test_fully_cached_dataset_contributes_scores_without_inventing_rankings(tmp_path):
    panel, parts = _example("regression")
    for record in parts[IDS[0]]:
        record.training_keys = np.arange(40)
    for dataset in IDS:
        np.savez(tmp_path / f"{dataset}.npz", **prepare_arrays(panel, dataset, parts[dataset]))
    with threadpool_limits(limits=1):
        tables = replay_dataset(panel, IDS[0], tmp_path)
    study.validate(panel, IDS[0], tables)
    assert tables["ranking_folds"].empty
    data = summarise(tables["budget_folds"], tables["ranking_folds"])
    assert data["dataset_quintiles"].empty
    assert data["budget_summary"].new_gain.eq(0).all()
    assert data["budget_summary"].new_saving.eq(0).all()


def test_allocation_includes_fully_cached_datasets_only_in_budget_panel():
    import matplotlib.pyplot as plt

    from study.notebook_views.acquisition import PERCENTAGES, allocation

    families = ("classification", "regression")
    summary = pd.DataFrame([dict(strategy="ridge", family=f, view="joint", budget=pct, datasets=2,
                                 over_random=0., over_random_low=0., over_random_high=0.)
                            for f in families for pct in PERCENTAGES])
    curves = pd.DataFrame([dict(family=f, view="joint", dataset_id=i, full_requests=int(j and i))
                           for j, f in enumerate(families) for i in range(2)])
    bins = pd.DataFrame([dict(strategy="ridge", family="regression", view="joint", dataset_id=1,
                              quintile=q, gain=0.) for q in range(1, 6)])
    data = dict(budget_summary=summary, dataset_curves=curves, dataset_quintiles=bins)
    try:
        fig, *_ = next(allocation(data, view="joint"))
        assert fig.axes[0].texts[0].get_text() == "All answers cached"
        assert "1 of 2" in fig.axes[1].get_title(loc="left")
        with pytest.raises(ValueError, match="Incomplete quintile"):
            next(allocation(dict(data, dataset_quintiles=bins.assign(dataset_id=0)), view="joint"))
    finally:
        plt.close("all")


def test_rank_control_removes_offsets_and_ignores_free_rows():
    from study.acquisition_policies import allocation_controls

    scores = np.array([-100., -3., -2., -2.])
    free = np.array([True, False, False, False])
    controls = allocation_controls(scores, free)
    assert np.array_equal(controls["coverage"], np.ones(4))
    assert np.allclose(controls["ridge_rank"], [0, 1 / 3, 5 / 6, 5 / 6])
    shifted = allocation_controls(scores + 500., free)
    assert np.array_equal(controls["ridge_rank"], shifted["ridge_rank"])
    assert not allocation_controls(scores, np.ones(4, bool))["ridge_rank"].any()
    assert study._protocol("transfer")["version"] == study._protocol("rows")["version"] == 1
    assert study._protocol("rows_v2")["version"] == study._protocol("shard")["version"] == 2


def test_replay_sensitivity_keeps_extremes_and_pairs_costs():
    from study.notebook_views.acquisition import allocation_checks, display_budgets

    rows = []
    for ds in ["a", "b"]:
        for p in ["linear", "tree"]:
            for provider in ["a", "b", "c"]:
                delta = -12. if (ds, p, provider) == ("a", "linear", "a") else .1
                for rule, pct, score in [("ridge", 0, .3), ("ridge", 25, .4 + delta), ("random", 25, .4)]:
                    rows.append(dict(dataset_id=ds, model_id=p, task_type="regression", provider=provider,
                                     outer_fold=0, baseline=.2, view="joint", strategy=rule, budget=pct, score=score))
    frame = pd.DataFrame(rows)
    totals, panels = allocation_checks({"budget_folds": frame})
    row = totals.iloc[0]
    assert row.wins == 1
    assert row.over_random == pytest.approx((1.1 - 12) / 12)
    assert row.median_provider == row.without_linear == pytest.approx(.1)
    assert row.omit_max == pytest.approx(.1)
    assert row.omit_min == pytest.approx(panels.over_random.min())
    assert row.cache_gain + row.new_gain == pytest.approx(row.over_random + .2)
    with pytest.raises(ValueError, match="Incomplete paired cached"):
        allocation_checks({"budget_folds": frame.iloc[1:]})
    raw = pd.DataFrame({"budget": [0, 25, 100], "over_random": [1e-17, .01, -1e-16]})
    assert list(display_budgets({"budget_summary": raw}).over_random) == [0, .01, 0]
    assert raw.over_random[0] != 0
    raw.loc[0, "over_random"] = .01
    with pytest.raises(ValueError, match="endpoints"):
        display_budgets({"budget_summary": raw})


def test_target_outcomes_cannot_change_row_priority_or_purchases(tmp_path, monkeypatch):
    from decisionlift.evaluations.common.acquisition_replay import RequestPlan

    panel, parts = _example("binary_classification")
    target = IDS[0]
    for dataset in IDS:
        data = prepare_arrays(panel, dataset, parts[dataset])
        np.savez(tmp_path / f"{dataset}.npz", **data)

    # Capture actual purchases, for every budget and both views in each held-out fold.
    original = RequestPlan.rank
    orders = []

    def observe(self, scores, **kwargs):
        replay = original(self, scores, **kwargs)
        orders.append((np.array(scores, copy=True), replay.masks.copy()))
        return replay

    monkeypatch.setattr(RequestPlan, "rank", observe)
    with threadpool_limits(limits=1):
        first = replay_dataset(panel, target, tmp_path)["budget_folds"]
        before = orders.copy()
        orders.clear()
        with open_arrays(tmp_path, panel, target) as stored:
            changed = dict(stored)
        for key, values in changed.items():
            if key.startswith("truth"):
                changed[key] = 1 - values
            elif key.startswith("target_"):
                changed[key] = -values - np.arange(len(values))
        np.savez(tmp_path / f"{target}.npz", **changed)
        second = replay_dataset(panel, target, tmp_path)["budget_folds"]
    assert before and not first.score.equals(second.score)
    for (x, bought), (y, again) in zip(before, orders, strict=True):
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(bought, again)


def test_replay_rejects_different_requests_across_predictors():
    panel, parts = _example("regression")
    endpoints = dict(panel.endpoints)
    endpoints.update({(d, "second", *k): v for (d, _, *k), v in panel.endpoints.items()})
    multiple = Panel(panel.datasets, ("linear", "second"), panel.providers, endpoints, panel.b1_hash)
    original = parts[IDS[0]][0]
    for key in ("keys", "training_keys"):
        other = SimpleNamespace(**{**vars(original), "predictor": "second"})
        setattr(other, key, getattr(original, key) + 1)
        with pytest.raises(ValueError, match="inconsistent requests"):
            prepare_arrays(multiple, IDS[0], [original, other])


def test_mismatched_folds_rejected():
    panel, parts = _example("regression")
    part = parts[IDS[0]][0]
    part.split_id = "other"
    with pytest.raises(ValueError, match="recipe or split"):
        prepare_arrays(panel, IDS[0], [part])
    part.split_id = "split"
    part.augmented = part.baseline
    with pytest.raises(ValueError, match="replay differs"):
        prepare_arrays(panel, IDS[0], [part])


def test_replay_panels_show_paired_changes_and_exclude_other_views():
    import matplotlib.pyplot as plt

    from decisionlift.evaluations.common.acquisition_replay import PERCENTAGES
    from study.notebook_views.acquisition import allocation

    curves, groups = [], []
    for family, effect in (("classification", .002), ("regression", -.027)):
        for pct in PERCENTAGES:
            delta = effect if pct == 25 else 0.
            curves.append(dict(family=family, view="joint", strategy="ridge", budget=pct, datasets=2,
                               over_random=delta, over_random_low=delta-.003, over_random_high=delta+.003,
                               over_coverage=-delta, over_coverage_low=-delta-.004, over_coverage_high=-delta+.004))
        for table in ("one", "two"):
            for q in range(1, 6):
                groups.append(dict(dataset_id=table, family=family, view="joint", strategy="ridge",
                                   quintile=q, gain=effect*q))
    data = {"budget_summary": pd.DataFrame([*curves, dict(curves[0], view="both", over_random=.5)]),
            "dataset_quintiles": pd.DataFrame(groups)}
    fig, name, caption = next(allocation(data, view="joint"))
    try:
        assert name == "b6_replay_joint" and "paired dataset" in caption
        for ax, delta in zip(fig.axes[2:], (.002, -.027), strict=True):
            for policy, value in (("Ridge − random", delta), ("Ridge − coverage", -delta)):
                (line,) = [trace for trace in ax.get_lines() if trace.get_label() == policy]
                assert dict(zip(line.get_xdata(), line.get_ydata()))[25] == value
    finally:
        plt.close(fig)
    data["budget_summary"].loc[0, "over_random"] = .1
    try:
        with pytest.raises(ValueError, match="budget endpoints"):
            next(allocation(data, view="joint"))
    finally:
        plt.close("all")


def test_budget_comparison_preserves_uncertainty_and_total_cost_denominator():
    from study.notebook_views.acquisition import budget_table, policy_comparison

    raw = pd.DataFrame([
        dict(family="regression", datasets=9, budget=b, strategy="ridge", view="joint",
             total_saving=.143, over_random=-.02, over_random_low=-.029, over_random_high=.001,
             over_coverage=.005, over_coverage_low=.002, over_coverage_high=.008) for b in (25, 50)])
    selected = budget_table({"budget_summary": raw})
    results = policy_comparison(selected)
    assert results.reference.tolist() == ["random", "coverage"]
    assert results["low"].tolist() == [-.029, .002]
    assert results["high"].tolist() == [.001, .008]
    assert results.total_saved.tolist() == ["14.3%"] * 2
    assert results.metric.eq("R²").all()
    with pytest.raises(ValueError, match="Several joint"):
        policy_comparison(pd.concat([selected, selected]))


@pytest.mark.parametrize("mismatch", [None, "providers", "predictors"])
def test_prepare_uses_selected_cohort_before_loading_folds(tmp_path, monkeypatch, mismatch):
    from study import acquisition_data as data
    from study import acquisition_inputs

    panel = Panel({"toy": "regression"}, ("table",), ("new1", "new2"), {}, "verified")
    requested = []

    def source(dataset_id, *, cohort=None):
        requested.append((dataset_id, cohort))
        return SimpleNamespace(
            providers=("old",) if mismatch == "providers" else panel.providers,
            predictors=("other",) if mismatch == "predictors" else panel.models,
            folds=lambda: pytest.fail("Wrong source consumed") if mismatch else "rows",
        )

    def prepare_arrays(measured, dataset_id, parts):
        assert measured is panel and dataset_id == "toy" and parts == "rows"
        return dict(panel=panel.identity, dataset=dataset_id)

    monkeypatch.setattr(acquisition_inputs, "AcquisitionInputs", source)
    monkeypatch.setattr(data, "prepare_arrays", prepare_arrays)
    if mismatch:
        with pytest.raises(ValueError, match="measured B1"):
            data.prepare(panel, "toy", tmp_path)
        assert not list(tmp_path.iterdir())
    else:
        data.prepare(panel, "toy", tmp_path)
        with open_arrays(tmp_path, panel, "toy") as cached:
            assert cached["panel"] == panel.identity
    assert requested == [("toy", None)]
