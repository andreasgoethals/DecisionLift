"""B2: frozen text embeddings and decision + embedding combinations.

The study cohort pins its frozen encoders. The registered cohort includes installed
embedders with matching capabilities.
"""

from __future__ import annotations

from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec


def plan(cohort: str = "registered") -> dict:
    """Registered components plus the B2 arms of the campaign plan (configs only)."""
    from decisionlift.evaluations.common.campaign import benchmark_plan, phase_qualification

    arms = [arm for arm in benchmark_plan(cohort=cohort) if arm["phase"] == "B2"]
    qualification = phase_qualification("B2", arms, cohort=cohort)
    return {**EVALUATION.components(), "cohort": cohort, **qualification, "arms": arms}


EVALUATION = EvaluationSpec(
    name="B2",
    group="B",
    cohort_cells=spec.benchmark_cells,
    accepts_suite_argument=True,
    test_folds=spec.benchmark_test_folds,
    reexecute=spec.refit_benchmark_fold,
    title="B2: frozen text embeddings and decision + embedding combinations",
    selects=(spec.DATASETS, spec.ZERO_SHOT_DECISION, spec.ZERO_SHOT_EMBEDDERS, spec.PREDICTORS),
    entry_points=("decisionlift.evaluations.common.campaign",),
    entry_args=("--phase", "B2"),
    order=22,
    planner=plan,
)
