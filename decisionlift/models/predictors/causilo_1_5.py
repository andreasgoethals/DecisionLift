"""Causilo 1.5 using the publisher's full-context classifier and regressor."""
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


PREDICTOR = PredictorPlugin(name="causilo_1_5", family="main", categories="dtype",
                            cpu_only=False, order=8, builder=build)
