"""Redistribution is a separate review from reproducibility and technical verification."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from decisionlift.core.utils.serialization import digest
from decisionlift.results import artifacts


def register(suite):
    artifacts._part(suite.name, "suite")
    path = Path(__file__).parents[1] / "suites" / "redistribution" / (suite.name + ".json")
    if not path.is_file():
        return {}
    policy = json.loads(path.read_bytes())
    if (policy["suite"], policy["suite_version"]) != (suite.name, suite.version):
        raise ValueError("Redistribution review belongs to another release")
    return policy["datasets"]


def review(suite, index, sources):
    """Bind permission to the exact source revision and every public output in its panel."""
    for doc in (index, sources):
        if (doc["suite"], doc["suite_version"]) != (suite.name, suite.version):
            raise ValueError("Release identity mismatch")
    catalogue = {d["id"]: d for d in sources["datasets"]}
    allowed = set(suite.datasets)
    if (set(catalogue) != allowed or len(catalogue) != len(sources["datasets"])
            or {r["dataset"] for r in index["artifacts"]} != allowed):
        raise ValueError("Dataset coverage differs from the suite")
    policy = register(suite)
    for dataset in sorted(allowed):
        entry = policy.get(dataset, {})
        approval = entry.get("approval") or {}
        blocks = sorted((r for r in index["artifacts"] if r["dataset"] == dataset), key=lambda r: r["folder"])
        fingerprint = digest({"dataset": catalogue[dataset], "blocks": blocks})
        approved = (
            entry.get("source") == catalogue[dataset]["source"]
            and entry.get("revision") == catalogue[dataset]["revision"]
            and approval.get("panel_sha256") == fingerprint
            and approval.get("features") is True and approval.get("request_identifiers") is True
            and approval.get("model_terms") is True and approval.get("privacy") is True
            and all(isinstance(approval.get(k), str) and approval[k].strip()
                    for k in ("reviewer", "reviewed", "evidence", "terms", "attribution"))
        )
        if approved:
            date.fromisoformat(approval["reviewed"])
        yield {"dataset": dataset, "panel_sha256": fingerprint, "approved": approved,
               "source": entry.get("evidence"), "action": entry.get("action", "Obtain documented permission.")}
