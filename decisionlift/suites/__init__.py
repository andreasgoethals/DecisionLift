"""Benchmark suites: named, versioned selections of datasets and evaluations (`<name>.yaml`).

A suite never lists models: every registered component an evaluation selects (by capability)
takes part. Other projects add suites as a `SUITE` attribute (a YAML path or a mapping) in a
plug-in module (entry point or include path; see `decisionlift.core.registry`). `load` validates the suite against the registries, so a suite that names an
unregistered dataset or evaluation fails before anything runs.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from decisionlift.core import registry

SUITES_DIR = Path(__file__).parent
DEFAULT = "decisionlift-v1"


@dataclass(frozen=True)
class Suite:
    name: str
    version: int
    schema: str
    gates: tuple[str, ...]
    evaluations: tuple[str, ...]
    datasets: tuple[str, ...]
    components: str = "registered"
    #: How results are summarised (`decisionlift.results.headline` and `summaries`); not membership.
    headline: dict = field(default_factory=dict, compare=False)
    behaviour: dict = field(default_factory=dict, compare=False)
    cost: dict = field(default_factory=dict, compare=False)
    attestations: dict = field(default_factory=dict, compare=False)
    campaign_cohort: str = "registered"
    #: Decision-model cohort names: `{"default": name, "record_keys": {name: stored key}}`.
    cohorts: dict = field(default_factory=dict, compare=False)

    def cohort_key(self, name: str | None = None) -> str:
        """The stored key of a cohort name (`paper` -> `open_weight`); the default when None."""
        name = name or self.cohorts.get("default") or self.campaign_cohort
        return (self.cohorts.get("record_keys") or {}).get(name, name)
    #: Where the published result bundle lives (`{"dataset": "<owner>/<name>"}`; `decisionlift fetch`).
    hub: dict = field(default_factory=dict, compare=False)
    label_budget: dict = field(default_factory=dict, compare=False)

    def budget_plan(self, version: int) -> dict:
        """The portable reporting contract for a single B5 release."""
        if not self.label_budget:
            return {}
        draws = self.label_budget["draws"][int(version)]
        sizes = sorted(map(int, draws))
        extended = self.label_budget["extended"]
        return {"version": int(version), "draws": {str(k): v for k, v in draws.items()},
                "curves": {"main": {"datasets": "all_selected",
                                    "sizes": [n for n in sizes if n <= self.label_budget["main_max"]]},
                           "extended": {**extended, "sizes": sizes}}}


def cohort_key(name: str | None = None, suite: str = DEFAULT) -> str:
    """A cohort name's stored key in `suite` (without validating the suite's registries)."""
    raw = documents()[suite]
    cohorts = raw.get("cohorts") or {}
    name = name or cohorts.get("default") or raw.get("campaign_cohort", "registered")
    return (cohorts.get("record_keys") or {}).get(name, name)


def documents() -> dict[str, dict]:
    return registry.suite_documents(SUITES_DIR)


def available() -> list[str]:
    return sorted(documents())


def load(name: str = DEFAULT) -> Suite:
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", name) or ".." in name:
        raise ValueError(f"Invalid suite name {name!r}")
    entries = documents()
    if name not in entries:
        raise ValueError(f"Unknown suite {name!r}; available: {sorted(entries)}")
    raw = entries[name]
    if raw.get("components", "registered") != "registered":
        raise ValueError("A suite takes every registered component; it never lists models")
    # The installed suite owner controls attestations. A submission cannot supply its own.
    approval = SUITES_DIR / "attestations" / (name + ".json")
    attestations = json.loads(approval.read_text(encoding="utf-8")) if approval.is_file() else {}
    cohorts = dict(raw.get("cohorts") or {})
    keys = cohorts.get("record_keys") or {}
    campaign = keys.get(cohorts.get("default"), cohorts.get("default")) or raw.get("campaign_cohort", "registered")
    suite = Suite(campaign_cohort=campaign, cohorts=cohorts, attestations=attestations, name=raw["name"], version=int(raw["version"]), schema=raw["schema"],
                  gates=tuple(str(g) for g in raw.get("gates", ())),
                  evaluations=tuple(str(e) for e in raw["evaluations"]),
                  datasets=tuple(raw["datasets"]), headline=dict(raw.get("headline") or {}),
                  behaviour=dict(raw.get("behaviour") or {}), cost=dict(raw.get("cost") or {}),
                  hub=dict(raw.get("hub") or {}), label_budget=dict(raw.get("label_budget") or {}))
    known_evaluations = registry.evaluations()
    unknown = [e for e in (*suite.gates, *suite.evaluations) if e not in known_evaluations]
    if unknown:
        raise ValueError(f"Suite {name} names unregistered evaluations: {unknown}")
    members = (*suite.gates, *suite.evaluations)
    if len(set(members)) != len(members):
        raise ValueError(f"Suite {name} has a duplicate gate or evaluation")
    if any(known_evaluations[e].group == "gates" for e in suite.evaluations):
        raise ValueError(f"Suite {name} lists a gate among its experiments")
    if any(known_evaluations[g].group != "gates" for g in suite.gates):
        raise ValueError(f"Suite {name} lists an experiment among its gates")
    missing = [d for d in suite.datasets if d not in registry.datasets()]
    if missing or len(set(suite.datasets)) != len(suite.datasets):
        raise ValueError(f"Suite {name} names unregistered or duplicate datasets: {missing}")
    candidates = (suite.headline.get("strong_predictors") or {}).get("candidates") or []
    unknown = [p for p in candidates if p not in registry.predictors()]
    if unknown:
        raise ValueError(f"Suite {name} declares unregistered strong-predictor candidates: {unknown}")
    if suite.headline and suite.headline.get("evaluation") not in suite.evaluations:
        raise ValueError(f"Suite {name} takes its headline from an evaluation it does not include")
    if expected := suite.cost.get("allocation_review_sha256"):
        # Like gate attestations, corrections to a sealed record belong to the suite owner.
        path = SUITES_DIR / (name + ".allocations.json")
        if not path.is_file():
            raise ValueError(f"{name} requires its installed allocation review")
        data = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{name} allocation review differs from the suite")
        suite.cost["allocation_review"] = json.loads(data)
    return suite
