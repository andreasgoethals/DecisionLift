"""Optional Mindwell B5 walltimes from a completed, same-hardware study.

Use only after generating the qualified plan. The estimate can shorten a Slurm
request. It cannot change a fit, worker assignment, memory, or device count.
The timing table carries no labels, predictions or scores.
"""

import math
from collections import Counter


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
    rates = {}
    for (dataset, size, view), seconds in data.groupby(keys[:3]).seconds.mean().items():
        rates.setdefault(dataset, {}).setdefault(str(int(size)), {})[view] = float(seconds)
    return {"context": _context(plan), "source": plan["frozen"]["git_head"], "rates": rates, "rows": rows}


def task_hours(plan, task, reference):
    """Allow 2.5 times the longest worker's measured workload plus 30 minutes.

    Use the slower of 128 and 256 labels as a proxy for new 32/64 fits on
    the same dataset. Retain the native limit for any unsupported workload.
    """
    limit = task["resources"]["time_hours"]
    if (plan["profile_fold"] or plan["phase"] != "B5" or plan["route"]["cluster"] != "mindwell"
            or reference.get("context") != _context(plan) or task.get("gpus", 1) > 1
            or reference.get("rows", {}).get(task["dataset_id"]) != task["size"][0]):
        return limit
    queues = task.get("worker_arms")
    if not queues and task["workers"] == 1:
        queues = [task["arms"]]
    if (not queues or len(queues) != task["workers"] or not all(queues)
            or sorted(i for queue in queues for i in queue) != sorted(task["arms"])):
        return limit
    seconds = []
    for queue in queues:
        total = 0.0
        for index in queue:
            arm = plan["arms"][index]
            # The revised ridge fits have no equivalent in the original history.
            if arm["dataset_id"] != task["dataset_id"] or arm.get("regression_estimator") == "ridge":
                return limit
            sizes = (128, 256) if arm["training_size"] in (32, 64) else (arm["training_size"],)
            for_size = reference.get("rates", {}).get(task["dataset_id"], {})
            values = [for_size.get(str(n), {}).get(arm["feature_set"]) for n in sizes]
            if not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in values):
                return limit
            total += max(values)
        seconds.append(total)
    longest = max(seconds) * (1 if "outer_fold" in task else 5)
    return min(limit, max(2, math.ceil(0.5 + 2.5 * longest / 3600)))


def walltime_groups(plan, reference):
    """Map whole-hour requests to unchanged, zero-based Slurm array indices."""
    groups = {}
    for index, task in enumerate(plan["tasks"]):
        groups.setdefault(task_hours(plan, task, reference), []).append(index)
    return groups
