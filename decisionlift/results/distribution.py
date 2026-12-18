"""Redistribution is a separate review from reproducibility and technical verification."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from decisionlift.core.utils.serialization import digest
from decisionlift.results import artifacts


def policy(suite):
    artifacts._part(suite.name, "suite")
    path = Path(__file__).parents[1] / "suites" / "redistribution" / (suite.name + ".json")
    if not path.is_file():
        return {}
    policy = json.loads(path.read_bytes())
    if (policy["suite"], policy["suite_version"]) != (suite.name, suite.version):
        raise ValueError("Redistribution review belongs to another release")
    return policy


def register(suite):
    return policy(suite).get("datasets", {})


@dataclass(frozen=True)
class Selection:
    """The exact publishable subset requested by a maintainer. No wildcards or implicit expansion."""

    tables: tuple[str, ...] = ()
    features: tuple[tuple[str, str, str], ...] = ()

    def __post_init__(self):
        if not (self.tables or self.features):
            raise ValueError("Select at least one prepared table or feature block")
        if len(set(self.tables)) != len(self.tables) or len(set(self.features)) != len(self.features):
            raise ValueError("Duplicate publication selection")
        for dataset in self.tables:
            artifacts._part(dataset, "dataset")
        for model, dataset, view in self.features:
            artifacts._part(model, "model")
            artifacts._part(dataset, "dataset")
            if view not in {"joint", "per_column"}:
                raise ValueError("Choose joint or per_column")

    def reviews(self, suite, index, sources):
        """One fingerprint per input or block. Adding other models leaves prior approvals valid."""
        for doc in (index, sources):
            if (doc["suite"], doc["suite_version"]) != (suite.name, suite.version):
                raise ValueError("Release identity mismatch")
        rules = register(suite)
        catalogue = {item["id"]: item for item in sources["datasets"]}
        if len(catalogue) != len(sources["datasets"]) or set(catalogue) != set(suite.datasets):
            raise ValueError("Dataset coverage differs from the suite")
        blocks = {(r["component"], r["dataset"], r["representation"]): r for r in index["artifacts"]}
        if len(blocks) != len(index["artifacts"]) or not set(self.features) <= blocks.keys():
            raise ValueError("Unknown or duplicate feature block")
        items = [(key, "table", None) for key in self.tables]
        items.extend((d, f"{m}/{v}", blocks[m, d, v]) for m, d, v in self.features)
        for key, asset, block in items:
            if key not in catalogue or key not in index["dataset_sha256"]:
                raise ValueError(f"{key}: unknown dataset or missing row identity")
            source, entry = catalogue[key], rules.get(key, {})
            ref = entry.get("multabench", {})
            content = block or {k: ref.get(k) for k in ("study_frame_sha256", "split_id")}
            fingerprint = digest({
                "suite": suite.name, "version": suite.version, "dataset": source, "asset": asset,
                "row_binding": index["dataset_sha256"][key], "content": content,
            })
            approval = (entry.get("asset_approvals") or {}).get(asset) or {}
            flags = ("features", "request_identifiers", "model_terms") if block else ("prepared_table",)
            approved = (
                entry.get("source") == source["source"] and entry.get("revision") == source["revision"]
                and (block is not None or all(content.values()))
                and approval.get("asset_sha256") == fingerprint
                and all(approval.get(k) is True for k in (*flags, "privacy"))
                and all(isinstance(approval.get(k), str) and approval[k].strip()
                        for k in ("reviewer", "reviewed", "terms", "attribution", "evidence"))
            )
            if approved:
                date.fromisoformat(approval["reviewed"])
            yield {"dataset": key, "asset": asset, "asset_sha256": fingerprint, "approved": approved,
                   "terms": approval.get("terms"), "attribution": approval.get("attribution")}

    def require_approved(self, suite, index, sources):
        reviews = list(self.reviews(suite, index, sources))
        missing = [f"{r['dataset']}/{r['asset']}" for r in reviews if not r["approved"]]
        if missing:
            raise ValueError("No matching publication approval for " + ", ".join(missing) + ". Run decisionlift rights.")
        return reviews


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


def release_snapshot(suite, bundle, *, responses: bool):
    """Fingerprint a *verified* suite bundle independently of the viewer and date.

    The summary manifest binds every table and the inventory of individual records.
    The optional response index binds the feature identities and file checksums.
    """
    sources = json.loads((bundle / "summaries" / "sources.json").read_bytes())
    index = bundle / "response-index.json"
    if (sources["suite"], sources["suite_version"]) != (suite.name, suite.version):
        raise ValueError("A release must match its declared suite and protocol")
    body = {
        "schema": "decisionlift.release/1",
        "suite": suite.name,
        "suite_version": suite.version,
        "records": sources["records"],
        "records_sha256": digest(sources["record_sha256"]),
        "summaries_sha256": artifacts.sha256_file(bundle / "summaries" / artifacts.MANIFEST),
        "response_index_sha256": artifacts.sha256_file(index) if index.is_file() else None,
        "includes_features": responses,
        "headline_status": sources["headline"]["status"],
    }
    return {**body, "snapshot_sha256": digest(body)}
