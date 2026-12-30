"""Sourced decision-model properties (`config/general/2_feature_creation/model_properties.yaml`).

One row per provider in `extractors.yaml`. Every field is ``{value, verified, source}``;
a value that the local sources (extractors config, dm-library summaries, pinned tokenizer
configs) do not state is ``null`` with ``verified: false`` and is never guessed.

The table is an interpretation aid: it explains *who* the decision models are when their
outputs or downstream gains differ (A1, B6). It never selects providers, features or
predictors, and it never enters a decision request.
"""

from __future__ import annotations

import math

import pandas as pd

from decisionlift.core.utils.config import load_yaml

SCHEMA = "jevpfn.model_properties.v1"
CONFIG = "feature_creation/model_properties"
FIELDS = (
    "display_name", "publisher", "release", "revision", "parameters_billion", "parameters_note",
    "base_model", "architecture_family", "readout_type", "hidden_size", "num_layers",
    "context_tokens", "license", "training", "source_url",
)
#: Fields whose value must equal the provider's entry in extractors.yaml.
EXTRACTOR_KEYS = {"context_tokens": "context_tokens", "source_url": "reference"}
NUMERIC = {"parameters_billion": (int, float), "hidden_size": (int,), "num_layers": (int,),
           "context_tokens": (int,)}
#: Model-level covariates offered to B6 moderators.
COVARIATES = ("parameters_billion", "log10_parameters", "architecture_family", "readout_type")


def load(raw: dict | None = None, extractors: dict | None = None) -> dict:
    """The validated properties document."""
    raw = load_yaml(CONFIG) if raw is None else raw
    extractors = load_yaml("feature_creation/extractors") if extractors is None else extractors
    validate(raw, extractors)
    return raw


def validate(raw: dict, extractors: dict) -> None:
    if raw.get("schema") != SCHEMA:
        raise ValueError("Unknown model-properties schema")
    candidates = extractors["candidates"]
    providers = raw.get("providers") or {}
    if list(providers) != list(candidates):
        missing = sorted(set(candidates) - set(providers))
        extra = sorted(set(providers) - set(candidates))
        raise ValueError(f"Providers must match extractors.yaml in order; missing {missing}, extra {extra}")
    families, readouts = set(raw["architecture_families"]), set(raw["readout_types"])
    for provider, row in providers.items():
        if tuple(row) != FIELDS:
            raise ValueError(f"{provider}: fields must be exactly {FIELDS}")
        for name, cell in row.items():
            if set(cell) != {"value", "verified", "source"} or not isinstance(cell["verified"], bool):
                raise ValueError(f"{provider}.{name}: needs value, boolean verified and source")
            value = cell["value"]
            if value is None:
                if cell["verified"] or cell["source"] is not None:
                    raise ValueError(f"{provider}.{name}: a missing value is unverified and unsourced")
                continue
            if not cell["source"]:
                raise ValueError(f"{provider}.{name}: every stated value needs a local source")
            if name in NUMERIC and (isinstance(value, bool) or not isinstance(value, NUMERIC[name])
                                    or value <= 0):
                raise ValueError(f"{provider}.{name}: must be a positive number")
        if (family := row["architecture_family"]["value"]) is not None and family not in families:
            raise ValueError(f"{provider}: unknown architecture family {family}")
        if (readout := row["readout_type"]["value"]) is not None and readout not in readouts:
            raise ValueError(f"{provider}: unknown readout type {readout}")
        candidate = candidates[provider]
        expected_revision = candidate.get("revision") or candidate.get("model")
        if row["revision"]["value"] not in {expected_revision, candidate.get("version")}:
            raise ValueError(f"{provider}: revision differs from extractors.yaml")
        for field, key in EXTRACTOR_KEYS.items():
            if row[field]["value"] is not None and row[field]["value"] != candidate.get(key):
                raise ValueError(f"{provider}: {field} differs from extractors.yaml")


def table(raw: dict | None = None, *, verified_only: bool = False) -> pd.DataFrame:
    """One row per provider with plain values; unverified values become missing on request."""
    raw = load() if raw is None else raw
    rows = []
    for provider, row in raw["providers"].items():
        values = {"provider": provider}
        for name, cell in row.items():
            values[name] = cell["value"] if cell["verified"] or not verified_only else None
        values["verified_fields"] = sum(cell["verified"] for cell in row.values())
        rows.append(values)
    return pd.DataFrame(rows, columns=["provider", *FIELDS, "verified_fields"])


def covariates(raw: dict | None = None) -> pd.DataFrame:
    """Verified model-level covariates per provider (parameters, architecture, readout)."""
    frame = table(raw, verified_only=True)
    params = pd.to_numeric(frame.parameters_billion, errors="coerce")
    frame["parameters_billion"] = params
    frame["log10_parameters"] = [math.log10(v * 1e9) if pd.notna(v) else float("nan") for v in params]
    return frame[["provider", *COVARIATES]]


def display_table(raw: dict | None = None) -> pd.DataFrame:
    """Compact, readable view for notebooks: unverified values are marked, never filled."""
    raw = load() if raw is None else raw

    def shown(cell, digits=None):
        value = cell["value"]
        if value is None:
            return "not verified"
        if digits is not None and isinstance(value, float):
            value = f"{value:.{digits}f}"
        return f"{value}" if cell["verified"] else f"{value} (unverified)"

    rows = []
    for provider, row in raw["providers"].items():
        rows.append({
            "provider": provider,
            "model": shown(row["display_name"]),
            "publisher": shown(row["publisher"]),
            "parameters (B)": shown(row["parameters_billion"], 2),
            "architecture": shown(row["architecture_family"]),
            "readout": shown(row["readout_type"]),
            "context tokens": shown(row["context_tokens"]),
            "license": shown(row["license"]),
            "verified fields": f"{sum(c['verified'] for c in row.values())}/{len(FIELDS)}",
        })
    return pd.DataFrame(rows)


#: Compute time only (Slurm accounting); token or API prices never enter the profile.
COMPUTE_STAGE = "decision_feature_creation"


def _partial_feature_cost(job, scope, interrupted):
    """A completed retry can inherit responses generated by a timed-out allocation."""
    # A verified zero from the worker distinguishes a cold restart from a resume.
    reused = job.get("reused_requests")
    if type(reused) is int and reused >= 0:
        return reused > 0
    plan, group = job.get("plan_sha256"), job.get("group")
    for prior in interrupted:
        if prior.get("start") and job.get("end") and prior["start"] >= job["end"]:
            continue
        if plan and group is not None and prior.get("plan_sha256") and prior.get("group") is not None:
            if (prior["plan_sha256"], prior["group"]) == (plan, group):
                return True
            continue
        # Older single-table and whole-panel launches did not use grouped plans.
        keys = prior.get("dataset_ids")
        if keys:
            if not scope.isdisjoint(keys):
                return True
        elif prior.get("dataset_id") is None or prior["dataset_id"] in scope:
            return True
    return False


def compute_per_thousand(ledger: dict | None, token_audit: dict | None, providers) -> pd.DataFrame:
    """Successful decision-feature GPU-hours per 1,000 distinct decision requests, per provider.

    Only successful jobs on the audited datasets enter a whole-workload rate. A recorded
    ungrouped job without a dataset argument runs the full selection. Grouped jobs
    require their exact dataset lists. Unknown coverage retains the observed hours only.
    A resumed group also retains its successful hours, but those hours alone cannot
    account for requests inherited from another allocation.
    """
    hours = {}
    for row in (ledger or {}).get("summary", []):
        if (row.get("stage") == COMPUTE_STAGE and row.get("decision_model")
                and row.get("successful_jobs") and row["successful_gpu_hours"] > 0):
            hours[row["decision_model"]] = row["successful_gpu_hours"]
    completed, interrupted = {}, {}
    for job in (ledger or {}).get("jobs", []):
        if job.get("stage") == COMPUTE_STAGE and (job.get("gpu_hours") or 0) > 0:
            attempts = completed if job.get("state") == "COMPLETED" else interrupted
            attempts.setdefault(job["decision_model"], []).append(job)
    audit = token_audit or {}
    reports = {r["provider"]: r for r in audit.get("self_hosted", [])}
    rows = []
    for provider in providers:
        report = reports.get(provider, {})
        n = report.get("unique_inputs")
        datasets = (set(audit.get("dataset_ids") or (d["dataset_id"] for d in report.get("datasets", [])))
                    if report else set())
        jobs = completed.get(provider, [])
        h = hours.get(provider) if not jobs else sum(job["gpu_hours"] for job in jobs)
        covered = None
        partial_cost = overlap = False
        hardware = set()
        if datasets and jobs and all("dataset_id" in job for job in jobs):
            ids, matched_hours = set(), 0.0
            for job in jobs:
                if "dataset_ids" in job:
                    if not job["dataset_ids"]:
                        break
                    scope = set(job["dataset_ids"])
                else:
                    scope = datasets if job["dataset_id"] is None else {job["dataset_id"]}
                if scope.isdisjoint(datasets):
                    continue
                if not scope <= datasets:
                    break  # Cannot apportion a single allocation between different panels.
                partial_cost |= _partial_feature_cost(job, scope, interrupted.get(provider, ()))
                overlap |= not ids.isdisjoint(scope)
                hardware.add(job.get("hardware"))
                ids.update(scope)
                matched_hours += job["gpu_hours"]
            else:
                covered, h = len(ids), matched_hours
        if ledger is None:
            status = "no compute ledger"
        elif h is None:
            status = "no successful GPU job in the ledger"
        elif not n:
            status = "no audited request count"
        elif covered is None:
            status = "successful-job dataset coverage unknown"
        elif covered < len(datasets):
            status = f"incomplete successful-job coverage ({covered}/{len(datasets)} datasets)"
        elif overlap:
            status = "overlapping successful feature jobs, single-pass GPU cost unverified"
        elif partial_cost:
            status = "resumed feature work, full GPU cost unverified"
        elif len(hardware) > 1:
            status = "inconsistent hardware across feature jobs"
        else:
            status = "measured"
        rows.append({"provider": provider, "successful_gpu_hours": h, "distinct_requests": n,
                     "successful_datasets": covered, "audited_datasets": len(datasets) if datasets else None,
                     "request_audit_id": report.get("audit_id"),
                     "hardware": next(iter(hardware)) if len(hardware) == 1 else None,
                     "gpu_hours_per_1000_requests": h / n * 1000 if status == "measured" else None,
                     "compute_status": status})
    frame = pd.DataFrame(rows)
    for column in ("successful_gpu_hours", "distinct_requests", "gpu_hours_per_1000_requests"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def decision_providers(properties: pd.DataFrame, *frames: pd.DataFrame) -> list[str]:
    """Providers of `properties`, then registered decision models measured only in `frames`.

    The static property file describes the study's models. A registered extension model has
    no row there, yet must appear (with missing properties) rather than vanish from a table.
    """
    from decisionlift.core import registry

    known = list(dict.fromkeys(properties.provider)) if not properties.empty else []
    registered = registry.discover("decision")
    extra = [p for frame in frames if frame is not None and not frame.empty and "provider" in frame
             for p in frame.provider if p in registered and p not in known]
    return [*known, *dict.fromkeys(extra)]


def profile_table(compute: pd.DataFrame | None = None, raw: dict | None = None) -> pd.DataFrame:
    """A1 model profile: size, readout, architecture family and compute per 1,000 requests."""
    raw = load() if raw is None else raw
    properties = table(raw, verified_only=True)
    frame = properties[["provider", "display_name", "parameters_billion", "readout_type",
                        "architecture_family"]].copy()
    if compute is None or compute.empty:
        frame["gpu_hours_per_1000_requests"] = float("nan")
        frame["compute_status"] = "waiting for export"
        return frame
    merged = frame.merge(compute, on="provider", how="left")
    extra = decision_providers(frame, compute)[len(frame):]
    if not extra:
        return merged
    return pd.concat([merged, compute[compute.provider.isin(extra)]], ignore_index=True)
