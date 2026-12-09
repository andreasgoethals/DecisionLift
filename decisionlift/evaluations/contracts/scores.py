"""A passed predictor contract as `decisionlift.score/1` records (one per fixture dataset).

Each configuration is one feature case of one fixture: `arm` the feature case, `predictor`
the model, `feature_set` the stored fixture feature set. Its metric is the mean headline
score (`results.scoring.HEADLINE_METRICS`) over the five outer-test folds read back from the
durable records when the contract ran; `per_fold` names those records (not prediction
artifacts, so `results.scoring.recompute` does not apply). Fixture scores describe synthetic
data: they document that the adapter produced valid predictions, never predictive utility.
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import UTC, datetime

from decisionlift.core import registry
from decisionlift.results.schema import (
    Component,
    Configuration,
    Cost,
    DatasetRef,
    Provenance,
    ScoreRecord,
)

EVALUATION = "contracts"


def _component(model):
    try:
        plugin = registry.predictor(model)
    except (KeyError, ValueError):
        return Component(kind="predictor", name=model, revision="unknown")
    kind = "native" if getattr(plugin, "family", None) == "text" else "predictor"
    revision = registry.component_revision(plugin, required=False) or "unknown"
    return Component(kind=kind, name=model, revision=str(revision))


def contract_score_records(report, *, suite="contracts", commit=None, dirty=None, created=None):
    """Score records of one contract report; refuses a report that did not pass."""
    from decisionlift.evaluations.contracts.fixtures import CONTRACT_VERSION, PASSED

    if report.get("status") != PASSED:
        raise ValueError("Only a passed predictor contract has score records")
    if commit is None:
        from decisionlift.core.provenance import git_state

        commit, dirty = git_state()
    model = report["model"]
    by_dataset = defaultdict(list)
    for fixture in report["fixtures"]:
        if not fixture.get("dataset_id") or "outer_scores" not in fixture:
            raise ValueError("The contract report predates recorded fixture scores")
        by_dataset[(fixture["dataset_id"], fixture["data_identity"])].append(fixture)
    versions = {EVALUATION: report.get("contract_version", CONTRACT_VERSION)}
    versions.update({key: report[key] for key in ("evaluation_identity", "protocol_identity", "predictor_identity")
                     if report.get(key)})
    records = []
    for (dataset, revision), fixtures in sorted(by_dataset.items()):
        configurations = []
        for fixture in sorted(fixtures, key=lambda f: f["feature_case"]):
            folds = fixture["outer_scores"]
            values = [f["score"] for f in folds]
            finite = all(isinstance(v, int | float) and math.isfinite(v) for v in values) and values
            metric = folds[0]["metric"] if folds else "score"
            configurations.append(Configuration(
                arm=fixture["feature_case"], predictor=model,
                feature_set=f"predictor_fixture__{fixture['feature_case']}", status="ok" if finite else "error",
                metrics={metric: sum(values) / len(values) if finite else None, "folds": len(folds)},
                per_fold=[{k: f[k] for k in ("fold", "record", "rows", "metric", "score")} for f in folds]))
        records.append(ScoreRecord(
            evaluation=EVALUATION, evaluation_version=int(versions[EVALUATION]), suite=suite,
            component=_component(model), dataset=DatasetRef(name=dataset, revision=revision),
            configurations=tuple(configurations), cost=Cost(hardware=(report.get("settings") or {}).get("device")),
            provenance=Provenance(commit=commit or "unknown", versions=versions,
                                  created=created or datetime.now(UTC).isoformat(), dirty=dirty,
                                  job_ids=[str(report["job_id"])] if report.get("job_id") else [])))
    return records
