"""B5: amount of labelled data (training-size curves).
"""

from __future__ import annotations

from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec


def plan(cohort: str = "registered") -> dict:
    """Registered components plus the B5 arms of the campaign plan (configs only)."""
    from decisionlift.evaluations.common.campaign import benchmark_plan, phase_qualification

    arms = [arm for arm in benchmark_plan(cohort=cohort) if arm["phase"] == "B5"]
    qualification = phase_qualification("B5", arms, cohort=cohort)
    components = EVALUATION.components()
    eligible = {arm["dataset_id"] for arm in arms}
    unavailable = {name: "Row count is unknown or no configured training budget fits the dataset"
                   for name in components["datasets"] if name not in eligible}
    return {**components, "cohort": cohort, **qualification, "arms": arms, "unavailable_datasets": unavailable}


EVALUATION = EvaluationSpec(
    name="B5",
    group="B",
    cohort_cells=spec.benchmark_cells,
    accepts_suite_argument=True,
    test_folds=spec.benchmark_test_folds,
    reexecute=spec.refit_benchmark_fold,
    title="B5: amount of labelled data (training-size curves)",
    selects=(spec.DATASETS, spec.ZERO_SHOT_DECISION, spec.ZERO_SHOT_EMBEDDERS, spec.PREDICTORS),
    entry_points=("decisionlift.evaluations.common.campaign",),
    entry_args=("--phase", "B5"),
    order=25,
    planner=plan,
)
