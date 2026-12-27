"""B4: native-text systems.
"""

from __future__ import annotations

from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec


def plan(cohort: str = "registered") -> dict:
    """Registered components plus the B4 arms of the campaign plan (configs only)."""
    from decisionlift.evaluations.common.campaign import benchmark_plan, phase_qualification
    from decisionlift.evaluations.common.cohorts import study_arms

    arms = study_arms(benchmark_plan(cohort=cohort, only_phase="B4"))
    qualification = phase_qualification("B4", arms, cohort=cohort)
    return {**EVALUATION.components(), "cohort": cohort, **qualification, "arms": arms}


EVALUATION = EvaluationSpec(
    name="B4",
    group="B",
    cohort_cells=spec.benchmark_cells,
    accepts_suite_argument=True,
    test_folds=spec.benchmark_test_folds,
    reexecute=spec.refit_benchmark_fold,
    title="B4: native-text reference systems",
    selects=(spec.DATASETS, spec.NATIVE, spec.DECISION),
    entry_points=("decisionlift.evaluations.common.campaign",),
    entry_args=("--phase", "B4"),
    order=24,
    planner=plan,
)
