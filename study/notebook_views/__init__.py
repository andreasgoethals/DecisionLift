"""Notebook analyses for the DecisionLift study, available from a source checkout."""

from functools import cache


@cache
def __getattr__(name: str):
    """Paper predictor roster and markers, read lazily from the study's B1 configuration.

    Study-specific, so it lives here rather than in the framework's `reporting/style.py`.
    """
    if name not in ("MAIN_PREDICTORS", "PREDICTOR_MARKERS"):
        raise AttributeError(name)
    from decisionlift.api import load_yaml

    predictors = tuple(load_yaml("B1")["candidate_models"])
    if name == "MAIN_PREDICTORS":
        return predictors
    return dict(zip(predictors, ("o", "s", "D", "^", "v", "P", "X")))

FROZEN_ENCODERS = {"e5_small_v2": "E5-small-v2", "e5_large_v2": "E5-large-v2",
                   "qwen3_embedding_0_6b": "Qwen3-Emb-0.6B"}
