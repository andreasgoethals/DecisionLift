"""Offline reconciliation of stopped hosted requests. Never calls a provider.

Inspect with ``python -m decisionlift.features.extraction.recovery DATASET_ID``. A review file binds one exact
job-state hash or a single metered group to checksummed evidence. ``--review FILE`` previews; add ``--apply
--writers-stopped`` to record the resolution atomically. Cumulative charges and raw
responses are preserved, including the previous state and reviewer in permanent history.
"""

import argparse
import json
import math
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from decisionlift.core.utils import paths
from decisionlift.core.utils.acceptance import reviewed_acceptance
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import canonical_json, digest, file_sha256
from decisionlift.features.questions.requests import IntendedRequest

RECOVERY_SQL = """CREATE TABLE IF NOT EXISTS extraction_recoveries (
    recovery_id TEXT PRIMARY KEY, request_key TEXT NOT NULL, record_json TEXT NOT NULL,
    record_sha256 TEXT NOT NULL, created_utc TEXT NOT NULL)"""


def _job(db, key):
    cursor = db.execute("SELECT * FROM extraction_jobs WHERE request_key=?", (key,))
    row = cursor.fetchone()
    if row is None:
        raise ValueError("Unknown extraction request")
    job = dict(zip([c[0] for c in cursor.description], row))
    if job.get("release_evidence_json") is None:
        job.pop("release_evidence_json", None)  # Preserve reviews signed before the optional catalog evidence.
    return job


def inspect(path):
    """Return stopped job identities/accounting only; no raw text, secrets or writes."""
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='extraction_jobs'").fetchone():
            return []
        result = []
        for (key,) in db.execute(
            "SELECT request_key FROM extraction_jobs WHERE status!='completed'"
        ):
            job = _job(db, key)
            result.append(
                {
                    k: job[k]
                    for k in (
                        "request_key",
                        "status",
                        "attempts",
                        "reserved_usd",
                        "spent_usd",
                        "error_type",
                    )
                }
                | {
                    "expected_job_sha256": digest(job),
                    "raw_response_available": bool(job["raw_response_json"]),
                }
            )
        return result


def _resolved_state(before, approval):
    after = dict(before)
    action = approval.get("action")
    if action == "renew_rejected_attempts":
        if not (
            before["status"] == "pending"
            and before["error_type"] == "RejectedRetryable"
            and before["reserved_usd"] == 0
            and not before["raw_response_json"]
            and before["attempts"] > 0
        ):
            raise ValueError("Only verified unbilled rejections can renew attempts")
        after.update(attempts=0, owner_session=None, error_type=None)
    elif action == "reconcile_group":
        # Charges attach to the reviewed group. Row-level usage remains unknown.
        jobs, policy = approval["jobs"], approval["policy"]
        count, tokens = approval.get("billed_requests"), approval.get("input_tokens")
        provider = json.loads(before["request_json"])["settings"]["provider"]
        # Only the last attempt has a reservation. The retry counter also
        # includes documented unbilled rejections. Never bill those as calls.
        if (before["status"] not in {"sending", "ambiguous"} or before["raw_response_json"]
                or before["attempts"] < 1 or before["reserved_usd"] <= 0
                or approval.get("retry_if_response_missing") is not True
                or jobs.get(before["request_key"]) != digest(before)
                or provider != approval.get("provider") or before["policy_sha256"] != digest(policy)):
            raise ValueError("Only matching, unanswered reservations may share a reviewed total")
        if (type(count) is not int or not 1 <= count <= len(jobs)
                or type(tokens) is not int or not count <= tokens <= count * policy["token_bound"]):
            raise ValueError("Provider totals exceed the reviewed group bounds")
        after.update(reserved_usd=0, status="pending", attempts=0, owner_session=None, error_type=None)
    elif action == "reconcile_billing":
        if before["status"] not in {"sending", "ambiguous", "ambiguous_usage"}:
            raise ValueError("Only unresolved dispatch/usage states need billing reconciliation")
        charge, tokens = approval.get("charged_usd"), approval.get("input_tokens")
        if (
            isinstance(charge, bool)
            or not isinstance(charge, (int, float))
            or not math.isfinite(charge)
            or charge < 0
        ):
            raise ValueError("Provider-confirmed nonnegative charged_usd is required")
        if tokens is not None and (type(tokens) is not int or tokens < 0):
            raise ValueError("Confirmed input_tokens must be nonnegative or null")
        retry = approval.get("retry_if_response_missing")
        if type(retry) is not bool:
            raise ValueError("Explicit retry_if_response_missing true/false is required")
        after.update(
            reserved_usd=0,
            spent_usd=before["spent_usd"] + charge,
            input_tokens=((before["input_tokens"] or 0) + tokens)
            if tokens is not None
            else before["input_tokens"],
            status="received"
            if before["raw_response_json"]
            else ("pending" if retry else "resolved_no_response"),
            attempts=0,
            owner_session=None,
            error_type=None,
        )
        if "release_saved_answer" in approval:
            if (approval["release_saved_answer"] is not True or before["status"] != "ambiguous_usage"
                    or not before.get("raw_response_json") or tokens is None or retry):
                raise ValueError("Releasing a held answer requires its confirmed usage and no retry")
            projection = json.loads(before["raw_response_json"])
            fields = {"provider_response", "model", "usage"}
            if (not isinstance(projection, dict)
                    or set(projection) not in (fields, fields | {"version"})
                    or ("version" in projection and (
                        not isinstance(projection["version"], str) or not projection["version"].strip()
                    ))
                    or not isinstance(projection.get("provider_response"), dict)
                    or projection["usage"] is not None):
                raise ValueError("Only an unchanged, held provider envelope can be reviewed")
            # Preserve the native reply and all billing fields. Only the local envelope
            # carries a receipt. The original envelope also remains in the audit trail.
            projection["decisionlift_usage_review"] = {
                "approval_sha256": digest(approval), "request_key": before["request_key"],
                "envelope_sha256": digest(projection),
            }
            after["raw_response_json"] = canonical_json(projection)
    elif action == "retry_resolved_without_response":
        if (
            before["status"] != "resolved_no_response"
            or before["reserved_usd"]
            or before["raw_response_json"]
        ):
            raise ValueError("Only a settled request without a response can be reopened")
        after.update(status="pending", attempts=0, owner_session=None, error_type=None)
    else:
        raise ValueError("Unknown recovery action")
    return after


def resolve(path, review, *, apply=False, writers_stopped=False):
    """Compare-and-swap the reviewed job states; repeat approval is idempotent."""
    path = Path(path).resolve(strict=True)
    if apply and not writers_stopped:
        raise ValueError("Stop writers and supply --writers-stopped before applying recovery")
    # Same lock as hosted extraction and cache merging. No recovery during a paid call.
    with file_lock(path.with_suffix(".extraction.lock"), timeout=1):
        approval = reviewed_acceptance(review, stage="jev_request_recovery")
        recovery_id = file_sha256(Path(review))
        uri = path.as_uri() + ("?mode=rw" if apply else "?mode=ro")
        with closing(sqlite3.connect(uri, uri=True)) as db, db:
            db.execute("BEGIN IMMEDIATE" if apply else "BEGIN")
            dataset = db.execute("SELECT dataset_id FROM dataset_identity").fetchall()
            if dataset != [(approval.get("dataset_id"),)]:
                raise ValueError("Recovery approval belongs to a different dataset")
            if approval.get("action") == "reconcile_group":
                return _resolve_group(db, approval, recovery_id, apply)
            campaign = path.parent.name in {"stores", "replays"} and re.fullmatch(
                "[0-9a-f]{64}", path.parent.parent.name
            )
            return _resolve_one(db, approval, recovery_id, apply, campaign=bool(campaign))


def _resolve_group(db, approval, recovery_id, apply):
    """Settle one provider total for several lost replies, atomically, without guessing which was billed."""
    jobs = approval.get("jobs")
    if not isinstance(jobs, dict) or len(jobs) < 2:
        raise ValueError("A group needs at least two reviewed job hashes")
    if {"request_key", "expected_job_sha256", "charged_usd", "group_id"} & approval.keys():
        raise ValueError("An aggregate review cannot assign an individual charge")
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='imported_extraction_records'").fetchone():
        raise ValueError("Use the original ledger for an aggregate review")
    policy, = db.execute("SELECT settings_json FROM extraction_policy WHERE id=1").fetchone()
    if approval.get("policy") != json.loads(policy):
        raise ValueError("Group review does not match the admission policy")
    entries = []
    for key, sha in sorted(jobs.items()):
        member = dict(approval, group_id=recovery_id, request_key=key, expected_job_sha256=sha)
        entries.append(_resolve_one(db, member, digest([recovery_id, key]), apply))
    statuses = {row["status"] for row in entries}
    if len(statuses) != 1:
        raise ValueError("Incomplete group recovery")
    if apply and statuses == {"applied"}:
        from .spending import committed_for_admission

        # Also validate every group member before committing the transaction.
        total = committed_for_admission(db)
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='admission_balance'").fetchone():
            db.execute("UPDATE admission_balance SET amount=? WHERE id=1", (total,))
    return dict(status=statuses.pop(), recovery_id=recovery_id, jobs=len(entries),
                input_tokens=approval["input_tokens"], inference_performed=False)


def _resolve_one(db, approval, recovery_id, apply, *, campaign=False):
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE name='extraction_recoveries'"
    ).fetchone():
        prior = db.execute(
            "SELECT record_json,record_sha256 FROM extraction_recoveries WHERE recovery_id=?",
            (recovery_id,),
        ).fetchone()
        if prior:
            if digest(json.loads(prior[0])) != prior[1]:
                raise ValueError("Recovery history checksum mismatch")
            return {"status": "already_applied", "recovery_id": recovery_id}
    key = approval.get("request_key")
    before = _job(db, key)
    request = IntendedRequest.from_json(before["request_json"])
    if (
        request.cache_key != key
        or json.loads(request.provenance_json)["dataset_id"] != approval["dataset_id"]
    ):
        raise ValueError("Recovery job request identity differs")
    if digest(before) != approval.get("expected_job_sha256"):
        raise ValueError("Job state changed; inspect and review again")
    if "release_saved_answer" in approval and (not campaign or approval["action"] != "reconcile_billing"):
        raise ValueError("Held answers require a hosted campaign billing review")
    after = _resolved_state(before, approval)
    if campaign and approval["action"] == "reconcile_billing" and approval.get("input_tokens") is not None:
        from .hosted_usage import check_token_charge

        row = db.execute("SELECT settings_json FROM extraction_policy WHERE id=1").fetchone()
        if not row or digest(policy := json.loads(row[0])) != before.get("policy_sha256"):
            raise ValueError("Restore the admission policy for this hosted request")
        check_token_charge(approval["input_tokens"], policy["price"], approval["charged_usd"])
        if approval.get("release_saved_answer") and approval["input_tokens"] > policy["token_bound"]:
            raise ValueError("Held answer exceeds the approved input token bound")
    if apply:
        record = {
            "before": before,
            "after": after,
            "approval": approval,
            "approval_sha256": recovery_id,
            "created_utc": datetime.now(UTC).isoformat(),
        }
        db.execute(RECOVERY_SQL)
        db.execute(
            "INSERT INTO extraction_recoveries VALUES (?,?,?,?,?)",
            (
                recovery_id,
                key,
                canonical_json(record),
                digest(record),
                record["created_utc"],
            ),
        )
        columns = (
            "status",
            "attempts",
            "reserved_usd",
            "spent_usd",
            "input_tokens",
            "error_type",
            "owner_session",
        )
        if approval.get("release_saved_answer"):
            columns += ("raw_response_json",)
        db.execute(
            "UPDATE extraction_jobs SET "
            + ",".join(f"{c}=?" for c in columns)
            + " WHERE request_key=?",
            (*(after[c] for c in columns), key),
        )
    return {
        "status": "applied" if apply else "preview",
        "recovery_id": recovery_id,
        "request_key": key,
        "before_status": before["status"],
        "after_status": after["status"],
        "spent_usd": after["spent_usd"],
        "reserved_usd": after["reserved_usd"],
        "inference_performed": False,
    }


def ledger_path(dataset_id, hosted=None, *, request_only=False):
    """Select a registered dataset store, with no arbitrary path override."""
    if hosted is None:
        if request_only:
            raise ValueError("Request-only ledgers require --hosted")
        return paths.dataset_cache_path(dataset_id)
    provider, settings, group = hosted
    if (not re.fullmatch("[a-z][a-z0-9_]*", provider)
            or not re.fullmatch("[0-9a-f]{64}", settings) or group not in {"stores", "replays"}):
        raise ValueError("Invalid provider, settings digest or ledger group")
    base, _ = paths.hosted_paths(request_only=request_only)
    path = base / provider / settings / group / (paths.output_component(dataset_id) + ".sqlite3")
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("Expected an existing hosted ledger without links")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_id")
    parser.add_argument("--hosted", nargs=3, metavar=("PROVIDER", "SETTINGS_SHA256", "GROUP"),
                        help="Use a local hosted campaign ledger (stores or replays)")
    parser.add_argument("--request-only", action="store_true",
                        help="Inspect or reconcile an explicitly isolated request-only hosted ledger")
    parser.add_argument("--review", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--writers-stopped", action="store_true")
    args = parser.parse_args()
    if args.apply and not args.review:
        parser.error("--apply requires --review")
    path = ledger_path(args.dataset_id, args.hosted, request_only=args.request_only)
    result = (
        resolve(path, args.review, apply=args.apply, writers_stopped=args.writers_stopped)
        if args.review
        else inspect(path)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
