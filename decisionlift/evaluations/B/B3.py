"""B3: label-trained alternatives (label-trained encoders and label-trained classifiers).

The published plan pins its encoders. The exploratory registered cohort fits each matching
representation on the outer training partition and includes classifier probes on its frozen embedders.
"""

from __future__ import annotations

from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec


def plan(cohort: str = "registered") -> dict:
    """Registered components plus the B3 arms of the campaign plan (configs only)."""
    from decisionlift.evaluations.common.campaign import benchmark_plan, phase_qualification

    arms = [arm for arm in benchmark_plan(cohort=cohort) if arm["phase"] == "B3"]
    qualification = phase_qualification("B3", arms, cohort=cohort)
    return {**EVALUATION.components(), "cohort": cohort, **qualification, "arms": arms}


EVALUATION = EvaluationSpec(
    name="B3",
    group="B",
    cohort_cells=spec.benchmark_cells,
    accepts_suite_argument=True,
    test_folds=spec.benchmark_test_folds,
    reexecute=spec.refit_benchmark_fold,
    title="B3: label-trained alternatives (TAR and label-trained classifiers)",
    selects=(spec.DATASETS, spec.ZERO_SHOT_DECISION, spec.ZERO_SHOT_EMBEDDERS, spec.LABEL_TRAINED,
             spec.PREDICTORS),
    entry_points=("decisionlift.evaluations.common.campaign",),
    entry_args=("--phase", "B3"),
    order=23,
    planner=plan,
)
