"""Summary tables use one dataset panel per behaviour axis and tolerate null config sections."""
import numpy as np
import pandas as pd
import pytest

from decisionlift.results import summaries


def _rows(metric, values, component="x"):
    return [{"evaluation": "A2", "kind": "decision", "component": component, "dataset": d, "arm": "a",
             "variant": None, "metric": metric, "value": v} for d, v in values.items()]


AXIS = {"evaluation": "A2", "arm": "a", "metric": "m", "task_types": ["binclass"],
        "companion": {"metric": "ratio", "label": "Ratio"}}
TYPES = {"p": "binclass", "q": "binclass", "r": "binclass"}


def test_companion_needs_one_finite_value_per_counted_dataset():
    rates = {"p": .1, "q": .2, "r": .3}
    for ratio in ({"p": 1.0, "q": np.nan, "r": 3.0}, {"p": 1.0, "q": np.inf, "r": 3.0}):
        frame = pd.DataFrame(_rows("m", rates) + _rows("ratio", ratio))
        row, = summaries.behaviour_table(frame, {"axes": {"ax": AXIS}}, ["x"], dataset_types=TYPES).itertuples()
        assert row.status == "measured" and np.isnan(row.companion_value)
    frame = pd.DataFrame(_rows("m", rates) + _rows("ratio", {"p": 1.0, "q": 2.0, "r": 3.0}))
    row, = summaries.behaviour_table(frame, {"axes": {"ax": AXIS}}, ["x"], dataset_types=TYPES).itertuples()
    assert row.companion_value == pytest.approx(2.0)


def test_model_differences_and_site_rows_use_the_behaviour_panel():
    types = {**TYPES, "s": "regression"}  # s is outside the axis task types; t is outside the suite
    extra = {"s": 5.0, "t": 9.0}
    frame = pd.DataFrame(_rows("m", {"p": .1, "q": .2, "r": .3, **extra}, "x")
                         + _rows("m", {"p": .2, "q": .3, "r": .4, **extra}, "y"))
    config = {"axes": {"ax": AXIS}, "interval": {"resamples": 200, "seed": 0}}
    behaviour = summaries.behaviour_table(frame, config, ["x", "y"], dataset_types=types)
    assert set(behaviour.status) == {"measured"} and set(behaviour.datasets) == {3}
    table = summaries.model_differences(frame, pd.DataFrame(), [], config, behaviour, [], dataset_types=types)
    row, = table.itertuples()
    assert row.datasets == 3 and row.difference == pytest.approx(-.1)
    site = summaries.site_per_dataset(frame, pd.DataFrame(), [], config, dataset_types=types)
    assert sorted(site.dataset.unique()) == ["p", "q", "r"]


def test_null_secondary_section_is_treated_as_absent():
    from dataclasses import replace

    from decisionlift import suites
    from decisionlift.results import store

    suite = suites.load()
    assert "secondary" in suite.headline
    tables = summaries.build(replace(suite, headline={**suite.headline, "secondary": None}), store.default_root())
    assert "tar_gain_share" in tables["leaderboard"]


def test_relative_scale_uses_complete_fixed_roster_and_common_predictors():
    from decisionlift.results.headline import relative_panel

    rows = pd.DataFrame([
        dict(component=c, predictor=p, dataset=d, gain=v, raw_gain=v/2, baseline=.5)
        for d in ("first", "tie", "partial", "ceiling", "changed")
        for p in ("linear", "tree")
        for c, v in zip("abc", (0, .1, .2) if p == "linear" or d != "first" else (.2, .15, 0))
    ])
    tree = rows.predictor.eq("tree")
    rows.loc[tree & rows.dataset.eq("tie"), "raw_gain"] = .1
    rows.loc[tree & rows.dataset.eq("changed") & rows.component.eq("b"), "baseline"] = .4
    rows.loc[tree & rows.dataset.eq("ceiling"), "gain"] = float("nan")
    rows = rows[~(tree & rows.dataset.eq("partial") & rows.component.eq("a"))]
    table, scores = relative_panel(rows, "abc", ["linear", "tree"])
    assert table.loc[table.predictor.eq("tree") & table.dataset.ne("first"), "relative"].isna().all()
    assert scores.to_dict() == {"a": .5, "b": .625, "c": .5}
    assert "relative" not in rows

def test_field_order_excludes_only_ineligible_inputs_and_retains_missing_evidence():
    axis = {"evaluation": "A2", "arm": "order", "metric": "delta", "better": "lower",
            "exclude_datasets": ["single"]}
    types = dict(single="binary", left="binary", right="binary")
    frame = pd.DataFrame([dict(dataset=d, component="c", evaluation="A2", kind="decision",
                               variant=None, arm="order", metric="delta", value=.3)
                          for d in ("single", "left")])
    result = summaries.behaviour_table(frame, {"axes": {"order": axis}}, ["c"], dataset_types=types)
    assert result.loc[0, "expected_datasets"] == 2 and result.loc[0, "datasets"] == 1
    assert result.loc[0, "status"] == "partial" and pd.isna(result.loc[0, "value"])
