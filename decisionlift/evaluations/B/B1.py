"""B1: decision features in fixed structured predictors.
"""

from __future__ import annotations

from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec


def plan(cohort: str = "registered") -> dict:
    """Registered components plus the B1 arms of the campaign plan (configs only)."""
    from decisionlift.evaluations.common.campaign import benchmark_plan, phase_qualification

    components = EVALUATION.components()
    arms = [arm for arm in benchmark_plan(cohort=cohort) if arm["phase"] == "B1"]
    qualification = phase_qualification("B1", arms, cohort=cohort)
    providers = {a["provider"] for a in arms if a.get("provider")}
    models = {a["model"] for a in arms}
    return {**components, "cohort": cohort, **qualification, "arms": arms, "registered_outside_cohort": {
        "decision": sorted(set(components.get("decision", ())) - providers),
        "predictors": sorted(set(components.get("predictors", ())) - models),
    }}


EVALUATION = EvaluationSpec(
    name="B1",
    group="B",
    cohort_cells=spec.benchmark_cells,
    accepts_suite_argument=True,
    test_folds=spec.benchmark_test_folds,
    reexecute=spec.refit_benchmark_fold,
    title="B1: decision features in fixed predictors",
    selects=(spec.DATASETS, spec.ZERO_SHOT_DECISION, spec.PREDICTORS),
    entry_points=("decisionlift.evaluations.common.campaign",),
    entry_args=("--phase", "B1"),
    order=21,
    planner=plan,
)
