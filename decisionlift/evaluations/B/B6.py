"""B6: when decision features help (moderators and text-column refits).
"""

from __future__ import annotations

from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec


def plan(cohort: str = "registered") -> dict:
    """Registered components plus the B6 arms of the campaign plan (configs only)."""
    from decisionlift.evaluations.common.campaign import benchmark_plan, phase_qualification

    arms = [arm for arm in benchmark_plan(cohort=cohort) if arm["phase"] == "B6"]
    qualification = phase_qualification("B6", arms, cohort=cohort)
    return {**EVALUATION.components(), "cohort": cohort, **qualification, "arms": arms}


EVALUATION = EvaluationSpec(
    name="B6",
    group="B",
    cohort_cells=spec.benchmark_cells,
    accepts_suite_argument=True,
    test_folds=spec.benchmark_test_folds,
    reexecute=spec.refit_benchmark_fold,
    title="B6: when decision features help",
    selects=(spec.DATASETS, spec.ZERO_SHOT_DECISION, spec.PREDICTORS),
    entry_points=("decisionlift.evaluations.common.campaign",),
    entry_args=("--phase", "B6"),
    order=26,
    planner=plan,
)
