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
