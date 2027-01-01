"""The label cross-check cannot mutate or replace the published scoring data."""
import numpy as np
import pandas as pd
import pytest

from study import sentiment_audit as audit


def test_each_exact_text_counts_once_and_conflicts_are_excluded_on_either_side():
    frozen = pd.DataFrame({"Product_Description": ["a", "a", "b", "b", "c", "D", "e", "", None],
                           "Sentiment": ["A", "A", "B", "X", "C", "D", "E", "X", "X"]})
    reference = pd.DataFrame({"tweet_text": ["a", "a", "b", "c", "c", "d", "e", "", None],
                              audit._ANNOTATION: ["U", "U", "V", "W", "X", "X", "Y", "X", "X"]})
    actual = audit.crosswalk(frozen, reference)
    assert actual.to_numpy().sum() == 2 and actual.loc["A", "U"] == actual.loc["E", "Y"] == 1
    assert list(actual.index) == ["A", "E"]
    with pytest.raises(ValueError, match="unchanged"):
        audit.read_reference(b"unverified")


def test_post_hoc_swap_uses_names_and_preserves_input():
    y = np.array([3, 0, 1, 1, 2])
    labels = ["Positive", "Cannot Say", "Negative", "No Sentiment"]
    assert audit.alternative_labels(y, labels).tolist() == [0, 3, 1, 1, 2]
    assert y.tolist() == [3, 0, 1, 1, 2]


def test_omitting_sentiment_keeps_the_same_classification_panel_per_model():
    base = pd.DataFrame({"provider": "p", "dataset_id": ["a", audit.DATASET, "z"],
                         "metric": ["roc_auc", "roc_auc_ovr_macro", "spearman_expected_level"],
                         "value": [.9, .5, -.8]})
    row = audit.auc_sensitivity(base).iloc[0]
    assert row.all_datasets == pytest.approx(.7) and row.without_product_sentiment == .9
    partial = pd.concat([base, base.iloc[:1].assign(provider="q")])
    assert audit.auc_sensitivity(partial).empty
