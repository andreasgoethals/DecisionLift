"""Short-lived B5 transfers between separately scheduled Mindwell allocations.

For a new qualified B5 configuration using shared_cpu_v1, choose a bounded batch of
whole tasks from benchmark_jobs.plan. On a native CPU allocation call prepare_slot
once per distinct control (prep.control_key ignores the predictor), saving the returned
receipts in the batch manifest. For each predictor in that batch, call
benchmark_jobs.write_plan(bind_slots(plan, receipts)) and submit the usual generated
array command. The normal frozen-source, B0 and worker checks still apply.

Only after all dependent jobs and retries have finished, retire_slot(receipt) on
a CPU allocation. Never release a slot while dependent tasks are queued. A failed
job can reopen exactly the same slot. A retiring worker cannot race an active read.
There are 128 fixed slots, enough for the 96 controls of the largest paper dataset.
No automatic eviction, directory sweep, or submission takes place.

The CPU CLI takes a JSON request with the planned arm, cohort and slot. The digest
uses the same canonical JSON as benchmark_jobs. The returned receipt is also saved
next to the staged sample. Use the receipt as the retirement request.

    python -m decisionlift.platform.vsc.b5_handoff prepare batch.json --sha256 HASH --allow-model-runs
    python -m decisionlift.platform.vsc.b5_handoff retire receipt.json --sha256 HASH --consumers-finished
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from decisionlift.core import platform
from decisionlift.core.utils import paths
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import digest, file_sha256, write_json
from decisionlift.evaluations.common import b5_preparation as prep
from decisionlift.evaluations.common.data_efficiency import config

SLOTS = 128


def _slot(number, *, gpu=False):
    if type(number) is not int or number not in range(SLOTS):
        raise ValueError("Invalid B5 staging slot")
    root = paths.durable_project_override()
    partition = "gpu_b200" if gpu else "batch_graniterapids"
    if (not paths.on_cluster() or not os.environ.get("SLURM_JOB_ID")
            or os.environ.get("SLURM_CLUSTER_NAME") != "mindwell"
            or os.environ.get("SLURM_JOB_PARTITION") != partition
            or not paths.native_gpfs_project(root)):
        raise RuntimeError(f"B5 handoff requires Mindwell {partition} and native GPFS PROJECT")
    if not gpu:
        platform.require_cpu_staging()
        if paths.staging_root() != root:
            raise RuntimeError("CPU preparation requires direct access to PROJECT")
    folder = root.resolve() / paths.PROJECT_NAME / ".b5-staging"
    with platform.representation_inputs():
        if paths.require_project_output(folder) != folder:
            raise ValueError("B5 staging paths must not follow links")
    slot = folder / f"{number:03d}"
    if slot.is_symlink() or slot.with_suffix(".lock").is_symlink():
        raise ValueError("B5 staging slots must not follow links")
    return slot


def prepare_slot(arm, *, slot, cohort, allow_model_runs=False):
    """CPU producer. Publish the exact sample and receipt together after a successful fit."""
    dest = _slot(slot)
    frozen = platform.check_if_present()
    if not frozen["frozen"] or allow_model_runs is not True:
        raise RuntimeError("B5 staging requires frozen source and explicit opt-in")
    with file_lock(dest.with_suffix(".lock"), timeout=1):
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("B5 slot occupied. Finish and retire its consumers first.")
        with prep.prepare_sample(arm, cohort=cohort, scratch=dest.parent,
                                 allow_model_runs=True) as prepared:
            receipt = dict(slot=slot, generation=uuid4().hex, cohort=cohort, frozen=frozen,
                           control=prep.control_key(arm), identity=prepared.identity,
                           sha256=prepared.sha256, seconds=prepared.seconds)
            ready = prepared.path.parent / "ready"
            ready.mkdir()
            prepared.path.rename(ready / "sample.sqlite3")
            write_json(ready / "receipt.json", receipt)
            ready.rename(dest)
            return receipt


def bind_slots(plan, receipts):
    """Attach the exact handoffs needed by these tasks before the normal manifest is sealed."""
    if (plan["phase"] != "B5" or plan["route"]["cluster"] != "mindwell"
            or not (plan["profile_fold"] or plan.get("b0_release"))):
        raise ValueError("A B5 profile or a B0-pinned Mindwell production plan is required")
    cfg = config()
    arms = (plan["arms"][i] for task in plan["tasks"] for i in task["arms"])
    needed = {prep.control_key(arm) for arm in arms if prep.shared_control(arm, cfg)}
    bound = {}
    for receipt in receipts:
        key = receipt["control"]
        if key in needed:
            if key in bound or receipt["cohort"] != plan["cohort"]:
                raise ValueError("Duplicate B5 control or different cohort")
            bound[key] = receipt
    if not needed or bound.keys() != needed or len({r["slot"] for r in bound.values()}) != len(needed):
        raise ValueError("Every planned B5 control needs a distinct staging slot")
    return {**plan, "b5_handoffs": bound}


def _verify(slot, receipt):
    metadata = slot / "receipt.json"
    sample = slot / "sample.sqlite3"
    if (slot.is_symlink() or metadata.is_symlink() or sample.is_symlink()
            or not sample.is_file() or not metadata.is_file()
            or json.loads(metadata.read_text(encoding="utf-8")) != receipt):
        raise ValueError("Missing or replaced B5 staging receipt")
    return sample


@contextmanager
def open_slot(body, arm):
    """Hold the lease through run_arm, which verifies the payload and full scientific identity."""
    key = prep.control_key(arm)
    receipt = body["b5_handoffs"][key]
    if (body["phase"] != "B5" or body["cohort"] != receipt["cohort"]
            or body["frozen"] != receipt["frozen"] or not body["frozen"]["frozen"]
            or receipt["control"] != key):
        raise ValueError("B5 handoff does not match the frozen task")
    slot = _slot(receipt["slot"], gpu=body["gpu"])
    with file_lock(slot.with_suffix(".lock"), shared=True):
        sample = _verify(slot, receipt)
        yield prep.PreparedSample(sample, receipt["identity"], receipt["sha256"], None, receipt["seconds"])


def retire_slot(receipt):
    """Call after successful dependencies. Only the exact, intact generation can be removed."""
    slot = _slot(receipt["slot"])
    with file_lock(slot.with_suffix(".lock"), timeout=1):
        sample = _verify(slot, receipt)
        if ({p.name for p in slot.iterdir()} != {"sample.sqlite3", "receipt.json"}
                or file_sha256(sample) != receipt["sha256"]):
            raise ValueError("B5 slot has unexpected files or changed content")
        sample.unlink()
        (slot / "receipt.json").unlink()
        slot.rmdir()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "retire"))
    parser.add_argument("request", type=Path)
    parser.add_argument("--sha256", required=True)
    consent = parser.add_mutually_exclusive_group(required=True)
    consent.add_argument("--allow-model-runs", action="store_true")
    consent.add_argument("--consumers-finished", action="store_true")
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text(encoding="utf-8"))
    if digest(request) != args.sha256:
        raise ValueError("B5 handoff request changed")
    if args.action == "prepare" and args.allow_model_runs:
        receipt = prepare_slot(request["arm"], slot=request["slot"], cohort=request["cohort"],
                               allow_model_runs=True)
        print(json.dumps({"receipt": receipt, "receipt_sha256": digest(receipt)}))
    elif args.action == "retire" and args.consumers_finished:
        retire_slot(request)
    else:
        parser.error("Choose the confirmation matching the requested action")


if __name__ == "__main__":
    main()
