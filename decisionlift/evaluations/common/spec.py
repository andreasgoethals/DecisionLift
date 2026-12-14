"""Selections and callbacks used by the released evaluations."""

from decisionlift.core.spec import EvaluationSpec as EvaluationSpec
from decisionlift.core.spec import Selection as Selection

DATASETS = Selection("datasets", ("datasets",), (("selected", True),))
DECISION = Selection("decision", ("decision",))
ZERO_SHOT_DECISION = Selection("decision", ("decision",), (("training", "zero_shot"),))
EMBEDDERS = Selection("embedders", ("embedders",))
ZERO_SHOT_EMBEDDERS = Selection("embedders", ("embedders",), (("training", "zero_shot"),))
#: Every label-trained text representation: encoders, embedders and adapted decision models.
LABEL_TRAINED = Selection("label_trained", ("encoders", "embedders", "decision"),
                          (("training", "label_trained"),))
PREDICTORS = Selection("predictors", ("predictors",))
NATIVE = Selection("native", ("native",))


def benchmark_test_folds(dataset):
    from decisionlift.evaluations.common.protocol import public_test_folds

    return public_test_folds(dataset)


def refit_benchmark_fold(*, plan: dict):
    """Import the benchmark runtime only when a caller requests fresh inference."""
    from decisionlift.evaluations.common.campaign import reexecute_prediction

    return reexecute_prediction(plan=plan)


def benchmark_cells(cohort):
    """Match the owners used by the prediction writer to executable arm specifications.

    Maps each (evaluation, owner, dataset) cell to the configuration keys its score record
    must hold (`Configuration.key`: arm, predictor, variant), so a record holding only some
    planned configurations is partial rather than complete.
    """
    from decisionlift.evaluations.common.campaign import benchmark_plan, prediction_artifact_spec

    cells = {}
    for a in benchmark_plan(cohort=cohort):
        if a.get("unsupported_reason") or a.get("width_status") == "unsupported_width":
            continue
        artifact = prediction_artifact_spec(a)
        cell = (a["phase"], a.get("provider") or a.get("encoder") or a["model"], a["dataset_id"])
        cells.setdefault(cell, set()).add((artifact["arm"], a["model"], artifact["variant"]))
    return cells
