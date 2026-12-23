"""Optional Mindwell B5 walltimes from a completed, same-hardware study.

Use only after generating the qualified plan. The estimate can shorten a Slurm
request. It cannot change a fit, worker assignment, memory, or device count.
The timing table carries no labels, predictions or scores.
"""

import math
from collections import Counter
from copy import deepcopy


def _context(plan):
    return [plan["phase"], plan["model"], plan["route"]["cluster"], plan["route"]["partition"],
            plan["threads_per_worker"], plan["cohort"], plan["roster_sha256"]]


def history(plan, folds):
    """Summarise the verified outer-fold export for one previous production plan.

    The caller verifies the transfer digest. One tier contains the full arm list,
    even when its task list is a subset. Reject partial or duplicated arms.
    """
    if (plan["phase"] != "B5" or plan["profile_fold"] or plan["route"]["cluster"] != "mindwell"
            or plan.get("b5_revision") or not plan["arms"]):
        raise ValueError("Expected the completed Mindwell B5 reference plan")
    keys = ["dataset_id", "training_size", "feature_set", "provider", "encoder", "draw"]
    expected = Counter(tuple(a.get(key) for key in keys) for a in plan["arms"])
    if max(expected.values()) != 1:
        raise ValueError("Ambiguous B5 reference arms")
    data = folds.loc[folds.phase.eq("B5") & folds.model_id.eq(plan["model"])]
    if (len(data) != 5 * len(expected) or data.record_id.nunique() != len(data)
            or set(data.source_commit) != {plan["frozen"]["git_head"]}
            or not data.train_rows.eq(data.training_size).all() or not data.test_rows.gt(0).all()
            or not data.seconds.gt(0).all() or not math.isfinite(data.seconds.sum())):
        raise ValueError("B5 reference requires complete, positive timings from the same commit")
    ids = data[keys].astype(object).where(data[keys].notna(), None)
    matched = list(ids.itertuples(index=False, name=None))
    if (set(matched) != expected.keys() or set(data.outer_fold) != set(range(5))
            or len(set(zip(matched, data.outer_fold))) != len(data)):
        raise ValueError("Incomplete or duplicated B5 reference folds")
    tests = data.groupby(["dataset_id", "outer_fold"]).test_rows
    if tests.nunique().max() != 1:
        raise ValueError("Inconsistent outer test sizes in B5 reference")
    rows = tests.first().groupby("dataset_id").sum().to_dict()
    # A queue can hold only the slowest encoder. Do not average it with faster ones.
    sources = data.assign(source=[repr(pair) for pair in zip(ids.provider, ids.encoder)])
    means = sources.groupby([*keys[:3], "source"]).seconds.mean()
    rates = {}
    for (dataset, size, view), seconds in means.groupby(level=[0, 1, 2]).max().items():
        rates.setdefault(dataset, {}).setdefault(str(int(size)), {})[view] = float(seconds)
    # The slowest provider may run under a different sharing policy. A pooled
    # rate is transferable only when every contributing measurement agrees.
    density = {}
    if "device_workers" in data:
        for (dataset, size, view), subset in data.groupby(keys[:3]):
            counts = subset["device_workers"]
            if counts.isna().any() or counts.nunique() != 1:
                continue
            value = counts.tolist()[0]
            if type(value) in (int, float) and value > 0 and math.isfinite(value) and value == int(value):
                density.setdefault(dataset, {}).setdefault(str(int(size)), {})[view] = int(value)
    return {"context": _context(plan), "gpu": plan.get("gpu"), "source": plan["frozen"]["git_head"],
            "rates": rates, "rows": rows, "device_workers": density}


def _lookup(value, *keys):
    for key in keys:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def _queues(task, arm_count):
    """Return validated worker queues, or None if they do not cover each task arm once."""
    arms, workers, queues = task["arms"], task["workers"], task.get("worker_arms")
    if queues is None and workers == 1:
        queues = [arms]
    if (type(workers) is not int or not isinstance(arms, (list, tuple))
            or not isinstance(queues, (list, tuple)) or not queues or len(queues) != workers
            or not all(isinstance(queue, (list, tuple)) and queue for queue in queues)):
        return None
    flat = [index for queue in queues for index in queue]
    if (not all(type(index) is int and 0 <= index < arm_count for index in [*flat, *arms])
            or len(set(flat)) != len(flat) or sorted(flat) != sorted(arms)):
        return None
    return queues


def _same_device(plan, task, reference):
    """Accept zero or one GPU, matching the plan and reference where they record it."""
    gpu = plan.get("gpu")
    if gpu is not None and type(gpu) is not bool:
        return False
    gpus = task.get("gpus", 1 if gpu is None else int(gpu))
    if type(gpus) is not int or gpus not in (0, 1):
        return False
    saved = reference.get("gpu")
    return ((gpu is None or gpu is bool(gpus))
            and (saved is None or saved is bool(gpus)))


def task_hours(plan, task, reference):
    """Allow 2.5 times the longest worker's measured workload plus 30 minutes.

    Use the slower of 128 and 256 labels as a proxy for new 32/64 fits on
    the same dataset, and any measurement at the requested size if slower.
    Retain the native limit for any unsupported workload.
    """
    limit = task["resources"]["time_hours"]
    if (type(limit) is not int or limit < 1 or not isinstance(reference, dict)
            or plan["profile_fold"] or plan["phase"] != "B5" or plan["route"]["cluster"] != "mindwell"
            or plan.get("b5_revision") not in (None, 2) or reference.get("context") != _context(plan)
            or not _same_device(plan, task, reference)
            or _lookup(reference, "rows", task["dataset_id"]) != task["size"][0]):
        return limit
    if "outer_fold" in task and (type(task["outer_fold"]) is not int or not 0 <= task["outer_fold"] < 5):
        return limit
    queues = _queues(task, len(plan["arms"]))
    if queues is None:
        return limit
    seconds = []
    for queue in queues:
        total = 0.0
        for index in queue:
            arm = plan["arms"][index]
            # The revised ridge fits have no equivalent in the original history.
            if (arm["dataset_id"] != task["dataset_id"] or arm.get("regression_estimator") == "ridge"
                    or arm.get("b5_fit_version") == 3):
                return limit
            size, view = arm["training_size"], arm["feature_set"]
            sizes = (128, 256) if size in (32, 64) else (size,)
            if size not in sizes and _lookup(reference, "rates", task["dataset_id"], str(size), view) is not None:
                sizes = (*sizes, size)
            workers = task["workers"] if task.get("gpus", plan.get("gpu", True)) else 1
            counts = [_lookup(reference, "device_workers", task["dataset_id"], str(n), view) for n in sizes]
            if any(type(n) is not int or n != workers for n in counts):
                return limit
            values = [_lookup(reference, "rates", task["dataset_id"], str(n), view) for n in sizes]
            # A fold above the native limit cannot shorten it. The bound also rejects NaN and infinity.
            if not all(type(v) in (float, int) and 0 < v <= 3600 * limit for v in values):
                return limit
            total += max(values)
        seconds.append(total)
    longest = max(seconds) * (1 if "outer_fold" in task else 5)
    return min(limit, max(2, math.ceil(0.5 + 2.5 * longest / 3600)))


def apply_reference(plan, reference):
    """Return an independent plan with supported B5 time requests shortened.

    Call before writing the manifest. Tasks can share one resources dictionary,
    so read every original limit from the input and give each task its own copy.
    """
    result = deepcopy(plan)
    for original, task in zip(plan["tasks"], result["tasks"]):
        task["resources"] = {**task["resources"], "time_hours": task_hours(plan, original, reference)}
    return result


def walltime_groups(plan, reference):
    """Map whole-hour requests to unchanged, zero-based Slurm array indices."""
    groups = {}
    for index, task in enumerate(plan["tasks"]):
        groups.setdefault(task_hours(plan, task, reference), []).append(index)
    return groups


def load_reference(path, expected, plan):
    """Check the file once before signing any production arrays."""
    import hashlib
    import json
    from pathlib import Path

    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("B5 timing reference SHA-256 mismatch")
    ref = json.loads(raw)
    if (plan["phase"] != "B5" or plan["profile_fold"] or not isinstance(ref, dict)
            or not ref.get("source") or type(ref.get("gpu")) is not bool
            or ref["gpu"] is not plan["gpu"] or ref.get("context") != _context(plan)):
        raise ValueError("Incompatible B5 timing reference")
    return ref, expected


def retime_tier(manifest, verified):
    """Preserve the existing array and concurrency cap. Accommodate its slowest task."""
    ref, sha = verified
    result = apply_reference(manifest, ref)
    hours = max(t["resources"]["time_hours"] for t in result["tasks"])
    for task in result["tasks"]:
        task["resources"]["time_hours"] = hours
    result["walltime_reference"] = {"sha256": sha, "source": ref["source"]}
    return result
