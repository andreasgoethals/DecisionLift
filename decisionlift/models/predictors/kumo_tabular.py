"""Kumo tabular foundation model."""

from __future__ import annotations

from decisionlift.models.predictors._spec import PredictorPlugin, common


def build(task, settings, encoder, n_train):
    *_, params = common(task, settings)
    if params:
        raise ValueError(f"Unsupported Kumo estimator parameters: {sorted(params)}")
    from decisionlift.models.predictors.backends import KumoBackend
    return KumoBackend(task, settings, encoder.categorical_)


PREDICTOR = PredictorPlugin(
    name="kumo_tabular",
    family="main",
    categories=None,
    cpu_only=False,
    order=5,
    builder=build,
)
