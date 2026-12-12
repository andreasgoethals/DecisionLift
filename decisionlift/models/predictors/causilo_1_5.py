"""Causilo 1.5 using the publisher's full-context classifier and regressor.

The `causilo` package is imported only when an estimator is built. The keywords passed below
were checked on 9 December 2026 against the source of the pinned release tag
(nums-ai/causilo v1.5.1, `src/causilo/estimators.py`, `CausiloClassifier.__init__` and
`CausiloRegressor.__init__`; `docs/checkpoints.md`); the package is not installed in the
development environment, so signatures were read, not introspected:

* `checkpoint_path`: the manually staged `model.safetensors` (or its directory) with
  `config.json` beside it; the package checks weights, configuration and task before loading.
* `model_version="1.5"` (the default; consulted only when no checkpoint path is given),
  `mode="default"` (accepted: "default", "light", None; excludes `n_estimators`, which then
  resolves to 4 classifier / 8 regressor members), `device`, `random_state` (non-negative
  seed) and `max_context=None` (all eligible context rows).
* `fit(X, y)`, `predict_proba(X)` in `classes_` order and the regressor's `predict(X)` with its
  default `output_type="mean"` are used unchanged by the shared adapter.

Not passed, because no published value is recorded and an unverified keyword would change the
reviewed estimator:

* `threads`: B1 declares 8 for the CPU side; the GPU estimator receives no thread argument.
* categorical indices: categories reach Causilo as pandas `category` columns
  (`categories="dtype"`), which the publisher's preprocessing reads itself.
* `max_classes`: no published class limit is recorded, so the plug-in declares none.

Real checkpoint loading, CUDA execution and the class order of a real fit are B0 contract
evidence on the cluster, not established here.
"""
from __future__ import annotations

import importlib
from pathlib import Path

from decisionlift.models.predictors._spec import PredictorPlugin, common


def build(task, settings, encoder, n_train):
    from decisionlift.models.predictors.backends import _checkpoint

    _, suffix, seed, device, params = common(task, settings)
    if params:
        raise ValueError(f"Undeclared Causilo parameters: {sorted(params)}")
    weights = Path(_checkpoint(settings, task))
    config = Path(_checkpoint({"checkpoints": settings["inference_configs"]}, task))
    if weights.name != "model.safetensors" or config != weights.with_name("config.json"):
        raise ValueError("Causilo requires the verified config.json beside its task-specific weights")
    estimator = getattr(importlib.import_module("causilo"), "Causilo" + suffix)
    return estimator(checkpoint_path=str(weights), model_version="1.5", mode="default",
                     device=device, random_state=seed, max_context=None)


#: Weights: Causilo License v1.0, non-commercial research and evaluation only (code is
#: Apache-2.0); recorded from the tfm-library summary of the technical report (`#causilo`).
WEIGHT_LICENSE = "Causilo-License-v1.0 (non-commercial research and evaluation)"

PREDICTOR = PredictorPlugin(name="causilo_1_5", family="main", categories="dtype",
                            cpu_only=False, order=8, builder=build, weight_license=WEIGHT_LICENSE)
