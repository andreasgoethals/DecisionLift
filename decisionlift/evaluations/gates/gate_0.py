"""Gate 0: qualification before feature creation.

Static registry checks (`contracts.checks`) cover every registered dataset, decision model and
embedder; the native Experiment 0 review each added provider needs before production
extraction is produced by the entry point. Gate 0 has no versioned config of its own.
"""

from __future__ import annotations

from decisionlift.core.platform import reference_entrypoint
from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec
from decisionlift.evaluations.contracts import checks


def checks_plan() -> dict:
    from decisionlift.core import registry
    from decisionlift.core.utils.config import load_yaml

    problems = checks.run(("datasets", "decision", "embedders"))
    if problems:
        return {"problems": problems}
    roster = set(load_yaml("B1")["candidate_extractors"])
    pins = load_yaml("extractors")["candidates"]
    installed = registry.decision_models()
    for name in sorted(roster):
        model = installed.get(name)
        declaration = pins.get(name, {})
        if model is None or (model.model, model.revision) != (declaration.get("model"),
                                                            declaration.get("revision") or declaration.get("version")):
            problems.append(f"{name}: release declaration and installed checkpoint differ")
    return {"problems": problems, "registered_outside_release": sorted(set(installed) - roster),
            "scope": "static interface, release pins and separately recorded native qualification"}


EVALUATION = EvaluationSpec(
    name="0",
    group="gates",
    title="0: qualification before feature creation",
    selects=(spec.DATASETS, spec.DECISION, spec.EMBEDDERS),
    entry_points=(reference_entrypoint("0"),),
    order=0,
    config=None,
    planner=checks_plan,
)
