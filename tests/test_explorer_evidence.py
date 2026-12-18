"""Only compare complete panels and the registered text representations."""
import pandas as pd
import pytest

from decisionlift.reporting import benchmark, site


def test_additive_panel_tracks_paired_score_differences_and_fixed_reference():
    models = pd.DataFrame([{"component": name, "kind": "decision", "revision": name*40} for name in "abc"])
    sources = {"datasets": [{"id": "test"}], "headline": {"strong_predictors": ["p"]},
               "answer_reporting": {"reference": {"a": "a"*40, "b": "b"*40}}}
    scores = pd.DataFrame([
        {"arm": "non_text_plus_frozen_e5", "component": "e5_small_v2", "variant": "per_column/32", "value": .7},
        {"arm": "non_text_plus_frozen_e5", "component": "e5_small_v2", "variant": "joint/64", "value": .9},
        *[{"arm": "non_text_plus_both_plus_frozen_e5", "component": c,
           "variant": "encoder-e5_small_v2+per_column/32", "value": v} for c, v in zip("abc", [.8, .9, .1])],
    ]).assign(dataset="test", predictor="p", metric="roc_auc", evaluation="B2")
    result, = site._complement_cells(scores, sources, models)
    assert result["models"] == 2 and result["change"] == pytest.approx(.15)
    assert site._complement_cells(scores.drop(2), sources, models) == []
    assert site._complement_cells(pd.concat([scores, scores.iloc[[0]]]), sources, models) == []
    wrong = scores.copy()
    wrong.loc[2, "metric"] = "r2"
    assert site._complement_cells(wrong, sources, models) == []
    assert site._complement_cells(scores, sources, models.drop(0)) == []


def test_rank_associations_use_intersecting_datasets_and_preserve_raw_direction():
    cells = pd.DataFrame([
        (c, d, k, v) for i, c in enumerate("abcd")
        for d, k, v in [("match", "utility", .1*i), ("match", "error", .9-.1*i),
                        ("extra", "utility", 1.-.3*i), ("excluded", "error", .01*i)]
    ], columns=["component", "dataset", "measure", "value"])
    tables = {"site_per_dataset": cells, "behaviour": pd.DataFrame(
        {"component": list("abcd"), "axis": "error", "status": ["measured"]*3+["partial"]}),
        "cost": pd.DataFrame(), "leaderboard": pd.DataFrame(), "predictor_matrix": pd.DataFrame()}
    row, = benchmark.matched_associations(tables).to_dict("records")
    assert row == {"axis": "error", "datasets": 1, "models": 3, "rho": pytest.approx(-1)}
    tables["site_per_dataset"] = cells[cells.measure != "utility"]
    assert benchmark.matched_associations(tables).empty
