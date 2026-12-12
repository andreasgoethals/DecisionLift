"""Duplicate (dataset, predictor) scores are named in a clear error, never aggregated."""
import pandas as pd
import pytest

from decisionlift.results import headline


def test_duplicate_structured_scores_are_named():
    rows = [{"evaluation": "B1", "kind": "structured", "component": c, "dataset": "d1", "arm": "structured",
             "variant": None, "predictor": "lr", "score": s} for c, s in (("one", .5), ("two", .6))]
    rows.append({"evaluation": "B1", "kind": "structured", "component": "one", "dataset": "d2",
                 "arm": "structured", "predictor": "lr", "score": .4})
    config = {"evaluation": "B1", "strong_predictors": {"rule": "top_k_structured_mean", "k": 1,
                                                         "candidates": ["lr"], "structured_arm": "structured"}}
    with pytest.raises(ValueError, match=r"Duplicate.*d1.*lr"):
        headline.strong_predictors(pd.DataFrame(rows), config)
