"""Gate B0: Group B qualification (predictor contracts and full-fold profiles), before B1-B6.
"""

from __future__ import annotations

from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec
from decisionlift.evaluations.gates import checks


def checks_plan() -> dict:
    kinds = ("datasets", "decision", "embedders", "encoders", "predictors", "native")
    from decisionlift.core.class_support import unsupported_classes
    from decisionlift.core.registry import dataset
    from decisionlift.core.utils.config import load_yaml

    problems = checks.run(kinds)
    analysis = load_yaml("synthesis/analysis")
    eligible = []
    for name in analysis["confirmatory_datasets"]:
        meta = dataset(name).meta
        if not unsupported_classes("limix_2", meta.task_type, len(meta.classes)):
            eligible.append(name)
    if eligible != analysis["limix_supported_datasets"]:
        problems.append("The preregistered LimiX panel differs from the classifier's class limit")
    return {"problems": problems}


EVALUATION = EvaluationSpec(
    name="B0",
    group="gates",
    gate_scope="campaign",
    title="B0: Group B qualification (predictor contracts and full-fold profiles)",
    selects=(spec.DATASETS, spec.ZERO_SHOT_DECISION, spec.ZERO_SHOT_EMBEDDERS, spec.LABEL_TRAINED, spec.PREDICTORS, spec.NATIVE),
    entry_points=("decisionlift.evaluations.common.predictor_contracts", "decisionlift.evaluations.common.qualification",
                  "decisionlift.platform.vsc.preflight"),
    order=20,
    planner=checks_plan,
)
