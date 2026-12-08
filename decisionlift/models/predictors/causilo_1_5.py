"""Causilo 1.5 using the publisher's full-context classifier and regressor.

The `causilo` package is imported only when an estimator is built. Not passed, because the
pinned causilo==1.5.1 constructor cannot be checked here (the package is not installed in the
development environment and no source snapshot is vendored), and an unverified keyword
would change or break the reviewed estimator:

* `threads`: B1 declares 8 for the CPU side; the GPU estimator receives no thread argument.
* categorical indices: categories reach Causilo as pandas `category` columns
  (`categories="dtype"`), which the publisher's preprocessing reads itself.
* `max_classes`: no published class limit is recorded, so the plug-in declares none.
* the inference configuration: `inference_configs` is verified to be the `config.json`
  beside the task's weights, where `checkpoint_path` makes the publisher read it.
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
