"""Summary tables use one dataset panel per behaviour axis and tolerate null config sections."""
import numpy as np
import pandas as pd
import pytest

from decisionlift.results import headline, summaries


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
