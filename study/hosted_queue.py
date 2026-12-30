"""Resume reviewed dataset scopes on one funded route, with no cluster dependency."""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import dataclass

from decisionlift.api import digest, file_lock, paths


@dataclass(frozen=True)
class DatasetApproval:
    """The two exact approvals for the ordinary pilot and the paced extraction."""

    dataset_id: str
    pilot: str
    extraction: str


def run_window(pilot, extraction, approvals, *, max_new, transport):
    """Fill an allocation across datasets. Re-enter with the same approvals to resume.

    Campaign holds all ledger locks while spending. This additional lock prevents two
    queue runners for a provider from racing between the pilot and extraction. A failed
    provider never causes another provider's credentials or budget to be used.
    """
    if type(max_new) is not int or max_new < 1:
        raise ValueError("A positive window of new answers is required")
    return _run(pilot, extraction, approvals, max_new, transport)


def run_to_completion(pilot, extraction, approvals, *, transport):
    """Continue one provider across its signed datasets, including one pilot per dataset.

    The grant, expiry, provider quota and ledger checks still apply to every request.
    A failed or uncertain request stops this provider for reconciliation. Callers can
    run other providers independently, each with its own credentials and ledger.
    """
    return _run(pilot, extraction, approvals, None, transport)


def _run(pilot, extraction, approvals, max_new, transport):
    if (pilot.root != extraction.root or pilot.review != extraction.review
            or pilot.review["plan"].get("review_scope") != "dataset"):
        raise ValueError("Use one dataset-scoped campaign for the pilot and extraction")
    steps = list(approvals)
    if not steps or len({s.dataset_id for s in steps}) != len(steps):
        raise ValueError("Review each queued dataset exactly once")
    targets = {}
    for step in steps:
        preview = pilot.preview(step.dataset_id)
        paced = extraction.preview(step.dataset_id)
        if (preview["approval"] != step.pilot or paced["approval"] != step.extraction
                or preview.get("continuation") != paced.get("continuation")
                or preview["pilot_requests"] != 1 or "pacing" in preview):
            raise ValueError("Pilot and extraction approvals must match the reviewed dataset")
        targets[step.dataset_id] = preview["distinct_inputs"]

    # A finite upper bound derived solely from verified dataset sizes. Completed
    # answers reduce the actual work and never count against a new window.
    if max_new is None:
        max_new = sum(targets.values())

    with file_lock(pilot.root.parent / "queue.lock", timeout=1):
        usage = pilot.report()
        remaining = max_new
        for step in steps:
            if not remaining:
                break
            key = step.dataset_id
            row = usage["datasets"][key]
            before = row["completed"]
            if row["unresolved"] or row["held_usd"] or before > targets[key]:
                raise ValueError("Resolve the selected dataset before resuming its queue")
            if before == targets[key]:
                continue
            # Do not silently repeat a pilot for a partially completed dataset.
            if before:
                path = pilot.root / "pilots" / (paths.output_component(key) + ".json")
                if not path.is_file() or path.is_symlink() or path.resolve() != path:
                    raise ValueError("Restore the missing dataset pilot receipt")
                proof = digest(json.loads(path.read_bytes()))
            else:
                # The two campaign objects have distinct clocks but share one quota.
                if pilot is not extraction and extraction.gate.next_start:
                    pilot.gate.defer(extraction.gate.interval)
                with closing(transport()) as http:
                    receipt = pilot.execute("pilot", dataset_id=key, approval=step.pilot, http=http)
                proof = receipt["pilot_receipt"]
                if pilot is not extraction:
                    extraction.gate.defer(pilot.gate.interval)
            target = min(before + remaining, targets[key])
            if target > max(before, 1):
                with closing(transport()) as http:
                    extraction.execute("extract", dataset_id=key, approval=step.extraction,
                                       pilot_receipt=proof, through=target, http=http)
            usage = pilot.report()
            after = usage["datasets"][key]
            if after["completed"] != target or after["unresolved"] or after["held_usd"]:
                raise RuntimeError("The completed answer count differs from the reviewed scope")
            remaining -= target - before
    return dict(new=max_new - remaining, complete=all(
        usage["datasets"][k]["completed"] == n for k, n in targets.items()
    ), totals=usage["totals"])
