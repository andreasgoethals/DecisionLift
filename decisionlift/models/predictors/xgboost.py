"""XGBoost gradient-boosted trees (CPU). Framework catalogue, not qualified in the release study."""

from __future__ import annotations

import importlib

from decisionlift.models.predictors._catalogue import PositionalFrame, runtime
from decisionlift.models.predictors._spec import UNQUALIFIED, PredictorPlugin, common


def build(task, settings, encoder, n_train):
    classification, suffix, seed, device, params = common(task, settings)
    cls = getattr(importlib.import_module("xgboost"), "XGB" + suffix)
    # Native categorical splits on the training-fold pandas `category` vocabulary; NaN stays missing.
    return PositionalFrame(cls(random_state=seed, n_jobs=settings["threads"], device=device,
                               tree_method="hist", enable_categorical=True, **params))


PREDICTOR = PredictorPlugin(
    name="xgboost",
    family="main",
    categories="dtype",
    cpu_only=True,
    order=101,
    builder=build,
    runtime_settings=runtime({"xgboost": "3.4.1"}),
    status=UNQUALIFIED,
    extra="catalogue-xgboost",
)
