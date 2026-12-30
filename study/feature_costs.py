"""Reconcile the archived single-table feature allocations with the sealed A1 scores.

The scheduler, the inference timer and the request audit measure different things.
Only the aggregate and the hashes of the checked sources belong in a release.
"""

import hashlib
import json
import math
from collections import defaultdict

from decisionlift.api import aggregate_records, cost_table, gate_digest, load_suite


def reviewed_rates(suite=None, *, root=None):
    """Use the release definition in every study notebook, keeping old compute records intact."""
    suite = suite or load_suite()
    config = suite.cost
    records = (r for r in aggregate_records(suite.name, config["evaluation"], root=root)
               if r.component.kind == "decision")
    table = cost_table(records, config)
    # A model with no signed review may still have the archived successful-job metric.
    # Do not silently substitute that for the end-to-end rate.
    table = table.reindex(columns=["component", "requests", "hardware", "successful_gpu_seconds",
                                   "interrupted_gpu_seconds", "gpu_seconds_per_1000_requests"])
    table = table.dropna(subset=["interrupted_gpu_seconds", "gpu_seconds_per_1000_requests"]).copy()
    if table.component.duplicated().any():
        raise ValueError("Multiple reviewed costs for the same provider")
    table["gpu_hours_per_1000_requests"] = table.pop("gpu_seconds_per_1000_requests") / 3600
    table["compute_status"] = "reviewed extraction allocations including interruptions"
    return table.rename(columns={"component": "provider", "requests": "distinct_requests"})


def _checked_jobs(rows, datasets):
    completed = {j["dataset_id"]: j for j in rows if j["state"] == "COMPLETED"}
    if set(completed) != set(datasets) or len(completed) != sum(j["state"] == "COMPLETED" for j in rows):
        raise ValueError("Require one successful allocation per reviewed table")
    for job in rows:
        finished = completed.get(job["dataset_id"])
        if (not finished or job["state"] not in {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT"}
                or job["gpus"] != 1 or job["elapsed_seconds"] <= 0
                or not math.isclose(job["gpu_hours"] * 3600, job["elapsed_seconds"])
                or not job["start"] or not job["end"] or job["end"] < job["start"]
                or (finished is not job and job["end"] > finished["start"])):
            raise ValueError("Allocation is outside the reviewed single-table feature run")
    return sum(j["elapsed_seconds"] for j in completed.values())


def review_feature_costs(suite, ledger, journals, *, root=None):
    """Build the public review from two private evidence files. Never infer a missing duration."""
    raw, timing = ledger.read_bytes(), journals.read_bytes()
    providers, jobs, timers = defaultdict(list), {}, defaultdict(list)
    for job in json.loads(raw)["jobs"]:
        if job["stage"] != "decision_feature_creation" or not job.get("gpu_hours"):
            continue
        key = job["cluster"], str(job["job_id"])
        if key in jobs or job["partition"] != "gpu_b200" or not job["decision_model"]:
            raise ValueError("Duplicate or incompatible feature allocation")
        jobs[key] = job
        providers[job["decision_model"]].append(job)
    seen = set()
    for entry in json.loads(timing)["measurements"]:
        if entry["stage"] != "decision_inference":
            continue
        context = entry["context"]
        job = jobs.get((context["cluster"], str(context["job_id"])))
        if (not job or job["decision_model"] != entry["model"] or job["dataset_id"] != entry["dataset_id"]
                or not 0 <= entry["successful_wall_seconds"] <= job["elapsed_seconds"] + 1
                or entry["successful_items"] < 0 or entry["run_id"] in seen):
            raise ValueError("Unmatched or repeated inference measurement")
        seen.add(entry["run_id"])
        timers[entry["model"]].append(entry)
    reviews = {}
    for record in aggregate_records(suite.name, "A1", root=root):
        if record.component.kind != "decision" or record.component.name not in providers:
            continue
        name, cost = record.component.name, record.cost
        rows, runs = providers.pop(name), timers.pop(name, [])
        seconds = _checked_jobs(rows, suite.datasets)
        timed = sum(t["successful_items"] for t in runs)
        if (cost.hardware != "b200" or not cost.gpu_seconds or not cost.requests
                or not math.isclose(cost.gpu_seconds, seconds)
                or not 0 < timed <= cost.requests):
            raise ValueError("Archived score does not describe this audited workload")
        reviews[gate_digest(record)] = {
            "component": name, "requests": cost.requests, "successful_gpu_seconds": seconds,
            "interrupted_gpu_seconds": sum(j["elapsed_seconds"] for j in rows) - seconds,
            "timed_requests": timed, "inference_gpu_seconds": math.fsum(t["successful_wall_seconds"] for t in runs),
        }
    if providers or timers or not reviews:
        raise ValueError("Some feature allocations have no matching score")
    return {"ledger_sha256": hashlib.sha256(raw).hexdigest(),
            "timing_sha256": hashlib.sha256(timing).hexdigest(), "records": reviews}
