"""Continue a funded panel without rewriting paid pilots or releasing old reservations."""

from __future__ import annotations

import math
import sqlite3
from contextlib import closing

from decisionlift.api import digest, reviewed_acceptance


def read_continuation(path, review):
    """Review a cumulative panel ceiling or named interruptions on *other* datasets.

    The original per-dataset budget, release, tariff, expiry and rate gate still apply.
    A continuation cannot restart a failed request or change its billing status.
    """
    plan = review["plan"]
    if plan.get("review_scope") != "dataset" or plan.get("free_tier"):
        raise ValueError("Continuations require individual dataset reviews on a funded plan")
    expected = dict(provider=plan["provider"], campaign_approval=digest(review),
                    original_limit_usd=plan["credit_limit_usd"])
    body = reviewed_acceptance(path, stage="hosted_continuation", expected=expected)
    cap = body.get("total_grant_usd")
    if (type(cap) not in (int, float) or not math.isfinite(cap)
            or cap < plan["credit_limit_usd"] or body.get("provider_hard_stop") is not True):
        raise ValueError("Review the cumulative grant and confirm the provider hard stop")
    held = body.get("reserved_datasets")
    if not isinstance(held, dict) or not set(held) <= {i["dataset_id"] for i in review["inputs"]}:
        raise ValueError("List the reviewed reservations by dataset")
    if set(body) != set(expected) | {
        "stage", "reviewed_by", "accepted", "evidence", "total_grant_usd",
        "provider_hard_stop", "reserved_datasets",
    }:
        raise ValueError("Unexpected fields in the continuation review")
    return body


def reservation_snapshot(path, usage, limits):
    """Bind the exact set of unanswered requests without exposing their text."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT request_key, status, attempts, reserved_usd, spent_usd, error_type, "
            "raw_response_json IS NULL, policy_sha256 FROM extraction_jobs "
            "WHERE reserved_usd != 0 OR status NOT IN ('completed','pending') ORDER BY request_key"
        ).fetchall()
    bound = limits.max_billed_input_tokens * limits.input_price_per_million / 1e6
    if not rows or len(rows) != usage["unresolved"] or not math.isclose(
        usage["held_usd"], len(rows) * bound, rel_tol=1e-12
    ):
        raise ValueError("Require one full reservation per interrupted request")
    for _, status, _, reserved, _, error, missing, _ in rows:
        if status != "ambiguous" or reserved != bound or not missing or error not in {
            "HostedAPIError", "URLError", "ReadTimeout", "ReadError", "RemoteProtocolError",
        }:
            raise ValueError("Only fully reserved transport interruptions can be isolated")
    return dict(count=len(rows), held_usd=usage["held_usd"], sha256=digest(rows))


def check_reservations(campaign, report, selected, review):
    """Run again under every ledger lock immediately before spending."""
    allowed = review["reserved_datasets"] if review else {}
    if selected in allowed or any(row["unresolved"] or row["held_usd"] for row in report["replays"].values()):
        raise ValueError("Reconcile all outstanding charges for the selected dataset and replays")
    actual = {}
    for item in campaign.panel:
        name = item["dataset_id"]
        usage = report["datasets"][name]
        if usage["unresolved"] or usage["held_usd"]:
            if name == selected or name not in allowed:
                raise ValueError("Reconcile all outstanding charges before sending more requests")
            actual[name] = reservation_snapshot(campaign.store(item), usage, campaign.limits)
    if actual != allowed:
        raise ValueError("Reserved requests have changed since review")
