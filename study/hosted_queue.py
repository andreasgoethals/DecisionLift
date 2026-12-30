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
    A missing reply normally stops this route for reconciliation. The optional
    shared UnavailableHolds policy can retain the maximum charge and skip a
    single 502, 503 or 504 without retrying it. With continue_unaffected=True,
    the signed policy also covers disconnects, metered refusals and previously
    reviewed gaps. "complete" stays false until every answer is available.
    """
    return _run(pilot, extraction, approvals, None, transport)


def _checked_steps(pilot, extraction, approvals, *, allow_holds=False):
    if (pilot.root != extraction.root or pilot.review != extraction.review
            or pilot.review["plan"].get("review_scope") != "dataset"):
        raise ValueError("Use one dataset-scoped campaign for the pilot and extraction")
    if pilot.holds is not extraction.holds or (pilot.holds is not None and not allow_holds):
        raise ValueError("Share one outage policy for a complete queue")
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

    return steps, targets


def _pilot_receipt(pilot, key):
    path = pilot.root / "pilots" / (paths.output_component(key) + ".json")
    if not path.is_file() or path.is_symlink() or path.resolve() != path:
        raise ValueError("Restore the missing dataset pilot receipt")
    body = json.loads(path.read_bytes())
    if body.get("dataset_id") != key or body.get("approval") != digest(pilot.review):
        raise ValueError("Restore the correct dataset pilot receipt")
    return digest(body)


def _handoff(source, target):
    """Carry outstanding Retry-After delays between separately paced clients sharing one quota."""
    if source.gate is target.gate:
        return
    gate = source.gate
    with gate.lock:
        if not gate.next_start:
            return
        delay = max(gate.interval, gate.next_start - gate.clock())
    target.gate.defer(delay)


def _run(pilot, extraction, approvals, max_new, transport):
    steps, targets = _checked_steps(pilot, extraction, approvals, allow_holds=max_new is None)
    # A finite upper bound derived solely from verified dataset sizes. Completed
    # answers reduce the actual work and never count against a new window.
    if max_new is None:
        max_new = sum(targets.values())

    with file_lock(pilot.root.parent / "queue.lock", timeout=1):
        usage = pilot.report()
        remaining = max_new
        deferred = 0
        for step in steps:
            if not remaining:
                break
            key = step.dataset_id
            row = usage["datasets"][key]
            before = row["completed"]
            resume = before > 0 and pilot.holds is not None and pilot.holds.may_resume(key)
            if ((row["unresolved"] or row["held_usd"]) and not resume) or before > targets[key]:
                raise ValueError("Resolve the selected dataset before resuming its queue")
            if before == targets[key]:
                continue
            # Do not silently repeat a pilot for a partially completed dataset.
            if before:
                proof = _pilot_receipt(pilot, key)
            else:
                # The two campaign objects have distinct clocks but share one quota.
                _handoff(extraction, pilot)
                with closing(transport()) as http:
                    receipt = pilot.execute("pilot", dataset_id=key, approval=step.pilot, http=http)
                proof = receipt["pilot_receipt"]
                _handoff(pilot, extraction)
            target = min(before + remaining, targets[key])
            if target > max(before, 1):
                with closing(transport()) as http:
                    # The locked post-dispatch scan has already verified the entire panel.
                    # Use its result for progress only. The next preflight reads live ledgers.
                    usage = extraction.execute(
                        "extract", dataset_id=key, approval=step.extraction, pilot_receipt=proof,
                        through=target, http=http, return_report=True,
                    )
            else:
                usage = pilot.report()
            after = usage["datasets"][key]
            held = pilot.holds.count(key) if pilot.holds is not None else 0
            missing = pilot.holds.missing(key) if pilot.holds is not None else 0
            if (after["completed"] + missing != target or after["unresolved"] != held
                    or bool(after["held_usd"]) != bool(held)):
                raise RuntimeError("The completed answer count differs from the reviewed scope")
            deferred += missing
            remaining -= target - before
    return dict(new=max_new - remaining - deferred, complete=all(
        usage["datasets"][k]["completed"] == n for k, n in targets.items()
    ), totals=usage["totals"])


def run_replays(pilot, extraction, approvals, *, cohort, acceptance, transport):
    """Run the additional hosted A2 calls on one complete and qualified model.

    Process the three registered pilots before the primary comparisons. Freeze
    their export before starting the meaning reversals. Resuming verifies the
    existing proof and never regenerates the source ZIP cited by a running swap.
    The same grants and rate gates cover the original calls and every repeat.
    """
    from decisionlift.api import dataset_scope, load_yaml
    from decisionlift.evaluations.A import meaning_swap, robustness_export
    from decisionlift.evaluations.common import study_export
    from decisionlift.evaluations.common.qualification import benchmark_evidence, decision_selector
    from study.hosted_campaign import _fixed_primary_usage

    steps, targets = _checked_steps(pilot, extraction, approvals)
    provider = pilot.model.name
    if not acceptance or not cohort or pilot.model.request_only:
        raise ValueError("A2 requires a qualified provider, a named cohort and its reviewed B0 acceptance")
    roster, eligible = meaning_swap._scope(cohort)
    if (list(roster) != [provider] or set(targets) != set(dataset_scope(cohort))
            or set(targets) != {item["dataset_id"] for item in pilot.panel}):
        raise ValueError("Select exactly the complete reviewed one-model cohort for A2")
    first = load_yaml("A2")["qualifying_datasets"]
    second = meaning_swap.config()["qualifying_datasets"]
    if not set(first) <= targets.keys() or not set(second) <= set(eligible):
        raise ValueError("This panel lacks required A2 pilot datasets")
    settings = digest(pilot.settings)
    config = load_yaml("B1")
    if any(decision_selector(config, provider, key)["settings_sha256"] != settings for key in targets):
        raise ValueError("A2 settings differ from the selected feature release")
    by_dataset = {s.dataset_id: s for s in steps}

    with file_lock(pilot.root.parent / "queue.lock", timeout=1), paths.hosted_replay_workspace():
        study_export.require_export_allocation("A2")
        with _fixed_primary_usage():
            usage = pilot.report()
            if (usage["totals"]["unresolved"] or usage["totals"]["held_usd"]
                    or any(usage["datasets"][k]["completed"] != n for k, n in targets.items())):
                raise ValueError("A2 requires a complete panel with no outstanding charges")
            receipts = {key: _pilot_receipt(pilot, key) for key in targets}
            # Fail before a single paid trial if the supplied acceptance is inapplicable.
            benchmark_evidence(acceptance, {"phase": "B1", "model": "linear", "dataset_id": first[0],
                                            "feature_set": "non_text_plus_joint", "provider": provider},
                               required_cohort=cohort)

            def run(action, datasets, **kwargs):
                client = pilot if action.endswith("-pilot") else extraction
                other = extraction if client is pilot else pilot
                _handoff(other, client)
                with closing(transport()) as http:
                    for key in datasets:
                        step = by_dataset[key]
                        approval = step.pilot if client is pilot else step.extraction
                        client.execute(action, dataset_id=key, approval=approval, pilot_receipt=receipts[key],
                                       http=http, **kwargs)

            run("replay-pilot", first)
            run("replay", targets, acceptance=acceptance)
            if not robustness_export.export_path(cohort).exists():
                robustness_export.build(cohort=cohort)
            sources, checksum = meaning_swap._prior_export(cohort)
            if len(sources) != len(targets):
                raise ValueError("The paired A2 export must cover the selected panel exactly")
            for key in targets:
                meaning_swap._admitted_a2_run(sources, key, provider, settings)
            run("meaning-pilot", second)
            run("meaning", eligible, cohort=cohort)
            if not meaning_swap.export_path(cohort).exists():
                meaning_swap.build_export(cohort=cohort)
            _, reversal = meaning_swap.read_export(cohort=cohort)
            if reversal["status"] != "verified_export":
                raise ValueError("Missing or stale A2 meaning-reversal export")
        final = pilot.report()
        return dict(new=final["totals"]["completed"] - usage["totals"]["completed"],
                    totals=final["totals"], paired_sha256=checksum, meaning_sha256=reversal["sha256"])
