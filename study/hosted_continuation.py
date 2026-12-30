"""Continue a funded panel without rewriting paid pilots or releasing old reservations."""

from __future__ import annotations

import math
import sqlite3
from contextlib import closing
from threading import Lock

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


def reservation_snapshot(path, usage, limits, *, expected=None):
    """Bind the exact set of unanswered requests without exposing their text."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT request_key, status, attempts, reserved_usd, spent_usd, error_type, "
            "raw_response_json IS NULL, policy_sha256 FROM extraction_jobs "
            "WHERE reserved_usd != 0 OR status NOT IN ('completed','pending') ORDER BY request_key"
        ).fetchall()
    bound = limits.max_billed_input_tokens * limits.input_price_per_million / 1e6
    if expected is not None and {row[0] for row in rows} != expected:
        raise ValueError("Unresolved keys differ from the deferred requests")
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


class UnavailableHolds:
    """Bounded, process-local permission to defer missing HTTP 502, 503 or 504 replies.

    No automatic retry or write-off. A restart needs a fresh review of each
    outstanding reservation. A pilot always stops immediately on an error.
    """

    def __init__(self, maximum):
        if type(maximum) is not int or maximum < 1:
            raise ValueError("Choose a positive number of unavailable requests to hold")
        self._maximum = maximum
        self._owner = None
        self._pending = set()
        self._sealed = {}
        self._lock = Lock()

    @property
    def maximum(self):
        return self._maximum

    def bind(self, campaign):
        plan = campaign.review["plan"]
        if (plan.get("review_scope") != "dataset" or plan.get("free_tier")
                or plan.get("provider_hard_stop") is not True or campaign.model.request_only):
            raise ValueError("Service holds require a reviewed, funded dataset queue")
        owner = (digest(campaign.review), campaign.root, campaign._continuation_digest)
        if self._owner is not None and owner != self._owner:
            raise ValueError("Use separate outage limits for different campaigns")
        self._owner = owner

    def defer(self, key, error):
        """Keep the original reservation in place and never requeue this request."""
        from decisionlift.api import is_gateway_error

        if not is_gateway_error(error):
            return False
        with self._lock:
            used = sum(row["count"] for row in self._sealed.values())
            if key in self._pending or used + len(self._pending) >= self.maximum:
                return False
            self._pending.add(key)
            return True

    def verify(self, path, dataset, usage, limits):
        """Bind every unresolved charge to an exact missing reply before moving on."""
        with self._lock:
            if not self._pending:
                return 0
            saved = reservation_snapshot(path, usage, limits, expected=self._pending)
            if dataset in self._sealed:
                raise ValueError("Do not revisit an interrupted dataset before reconciliation")
            self._sealed[dataset] = saved
            self._pending.clear()
            return saved["count"]

    def review(self, prior):
        if self._pending:
            raise ValueError("Review interrupted requests from the previous dispatch first")
        original = prior["reserved_datasets"] if prior else {}
        if original.keys() & self._sealed.keys():
            raise ValueError("A prior reservation cannot be replaced")
        return {"reserved_datasets": {**original, **self._sealed}}

    def count(self, dataset):
        return self._sealed.get(dataset, {}).get("count", 0)
