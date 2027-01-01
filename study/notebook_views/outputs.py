"""A1 figures distinguish outcome alignment, answer distributions and peer agreement."""

from __future__ import annotations

from study.notebook_views.decision_diagnostics import (
    _models,
    data_order,
)


def per_dataset(table, mode, metrics, weighting="unique_inputs"):
    """One value per dataset, model and mode: text fields averaged with equal weight."""
    if table.empty:
        return table
    frame = table[table.representation.eq(mode) & table.weighting.eq(weighting)]
    keys = ["dataset_id", "dataset", "task", "provider"]
    return frame.groupby(keys, sort=False)[metrics].mean().reset_index()


ORDER_METRIC = "classification_auc"


def profile_order(values, roster=None):
    """Median ROC AUC over classification datasets, highest first."""
    return data_order(values, ORDER_METRIC, roster=roster or _models(values.provider))
