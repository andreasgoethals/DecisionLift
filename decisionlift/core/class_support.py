"""Classifier capabilities apply to the original vocabulary, before fitting or scheduling."""

from decisionlift.core.registry import predictor


def class_limit(model: str) -> int | None:
    return getattr(predictor(model), "max_classes", None)


def unsupported_classes(model: str, task: str, count: int) -> str | None:
    if task == "regression":
        return None
    limit = class_limit(model)
    if limit is not None and count > limit:
        return f"{model} supports at most {limit} classes; this task has {count}"
    return None


def eligible_arm(arm: dict) -> bool:
    return not arm.get("unsupported_reason") and arm.get("width_status") != "unsupported_width"
