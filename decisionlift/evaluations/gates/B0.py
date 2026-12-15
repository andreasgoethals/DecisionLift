"""Gate B0: Group B qualification (predictor contracts and full-fold profiles), before B1-B6.
"""

from __future__ import annotations

from decisionlift.core.platform import reference_entrypoint
from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec
from decisionlift.evaluations.contracts import checks


def checks_plan() -> dict:
    kinds = ("datasets", "decision", "embedders", "encoders", "predictors", "native")
    return {"problems": checks.run(kinds)}


EVALUATION = EvaluationSpec(
    name="B0",
    group="gates",
    gate_scope="campaign",
    title="B0: Group B qualification (predictor contracts and full-fold profiles)",
    selects=(spec.DATASETS, spec.ZERO_SHOT_DECISION, spec.ZERO_SHOT_EMBEDDERS, spec.LABEL_TRAINED, spec.PREDICTORS, spec.NATIVE),
    entry_points=("decisionlift.evaluations.contracts", "decisionlift.evaluations.common.qualification",
                  reference_entrypoint("B0")),
    order=20,
    planner=checks_plan,
)
