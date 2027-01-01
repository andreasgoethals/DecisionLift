"""Continue a funded panel without rewriting paid pilots or releasing old reservations."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from threading import Lock

from decisionlift.api import digest, reviewed_acceptance


def read_continuation(path, review):
    """Review a cumulative panel ceiling or exact missing replies on named datasets.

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


def _metered_refusal(raw, tokens, fee, limits):
    """Recognize only a complete, charged refusal. Never count it as a valid answer."""
    if not isinstance(raw, dict):
        return False
    usage = raw.get("usage")
    return (
        set(raw) == {"answers", "model", "usage"}
        and isinstance(raw["model"], str) and bool(raw["model"])
        and raw["answers"] == [{"name": "semantic", "type": "refusal"}]
        and isinstance(usage, dict) and type(usage.get("input_tokens")) is int
        and usage["input_tokens"] == tokens and 0 < tokens <= limits.max_billed_input_tokens
        and type(usage.get("output_tokens")) is int and usage["output_tokens"] == 0
        and math.isclose(fee, tokens * limits.input_price_per_million / 1e6, rel_tol=1e-12)
    )


def _reviewed_score(raw, tokens, fee, limits, model):
    """Recognize a fully metered, manually excluded score, never a valid feature."""
    if not isinstance(raw, dict) or set(raw) != {"answers", "model", "usage"}:
        return False
    usage, answers = raw["usage"], raw["answers"]
    return (
        isinstance(model, str) and model and raw["model"] == model
        and isinstance(answers, dict) and set(answers) == {"semantic"}
        and isinstance(answers["semantic"], dict) and answers["semantic"].get("type") == "score"
        and isinstance(usage, dict) and type(usage.get("input_tokens")) is int
        and usage["input_tokens"] == tokens and 0 < tokens <= limits.max_billed_input_tokens
        and type(usage.get("output_tokens")) is int and usage["output_tokens"] >= 0
        and math.isclose(fee, tokens * limits.input_price_per_million / 1e6, rel_tol=1e-12)
    )


@dataclass(frozen=True)
class _Gaps:
    """Immutable ledger evidence. A paid refusal never consumes a second reservation."""

    held: tuple = ()
    refused: tuple = ()
    rejected: tuple = ()

    @property
    def keys(self):
        return {r[0] for r in self.held + self.refused + self.rejected}

    def snapshot(self, usage):
        evidence = dict(held=self.held, refusals=self.refused) if self.refused else self.held
        # Existing reviews keep their exact seal when no score was explicitly excluded.
        result = dict(count=len(self.held), held_usd=usage["held_usd"], sha256=digest(evidence))
        if self.rejected:
            result.update(excluded_scores={r[-2]: r[-1] for r in self.rejected},
                          sha256=digest((evidence, self.rejected)))
        return result


def _gaps(path, usage, limits, *, excluded_scores=None, interrupted=False):
    if excluded_scores is not None and not isinstance(excluded_scores, dict):
        raise ValueError("Review invalid scores individually by their stored reply hashes")
    remaining = dict(excluded_scores or {})
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        records = db.execute(
            "SELECT request_key, status, attempts, reserved_usd, spent_usd, error_type, "
            "raw_response_json IS NULL, policy_sha256, raw_response_json, input_tokens, owner_session "
            "FROM extraction_jobs "
            "WHERE reserved_usd != 0 OR status NOT IN ('completed','pending') ORDER BY request_key"
        ).fetchall()
    held, refused, rejected = [], [], []
    bound = limits.max_billed_input_tokens * limits.input_price_per_million / 1e6
    for key, status, attempts, reserved, spent, error, missing, policy, raw, tokens, owner in records:
        row = (key, status, attempts, reserved, spent, error, missing, policy)
        if status == "invalid_response" and reserved == 0 and not missing:
            reply = json.loads(raw)
            sha = hashlib.sha256(raw.encode()).hexdigest()
            if error == "ValueError" and _metered_refusal(reply, tokens, spent, limits):
                refused.append((*row, digest(raw), tokens))
            elif (error == "ValueError" and attempts == 1 and policy and sha in remaining
                  and _reviewed_score(reply, tokens, spent, limits, remaining[sha])):
                rejected.append((*row, tokens, sha, remaining.pop(sha)))
            else:
                raise ValueError("Only metered refusals or explicitly reviewed invalid scores can be isolated")
        elif (status == "sending" and interrupted and reserved == bound and bound > 0
              and missing and tokens is None and spent == 0 and error is None and attempts > 0
              and re.fullmatch("[a-f0-9]{32}", owner or "") and re.fullmatch("[a-f0-9]{64}", policy or "")):
            # A stopped worker may have died after sending the request. Bind its
            # session into the review and keep the original reservation untouched.
            held.append((*row, owner))
        elif (status == "ambiguous" and reserved == bound and missing and error in {
            "HostedAPIError", "URLError", "ReadTimeout", "ReadError", "RemoteProtocolError",
            "ConnectError", "ConnectTimeout", "TimeoutError", "ConnectionResetError", "RemoteDisconnected",
        }):
            held.append(row)
        else:
            raise ValueError("Only fully reserved transport interruptions can be isolated")
    if not records or len(held) != usage["unresolved"] or not math.isclose(
        usage["held_usd"], len(held) * bound, rel_tol=1e-12
    ):
        raise ValueError("Require one full reservation per interrupted request")
    if remaining:
        raise ValueError("An excluded score is missing from this ledger")
    return _Gaps(tuple(held), tuple(refused), tuple(rejected))


def reservation_snapshot(path, usage, limits, *, expected=None, excluded_scores=None, writers_stopped=False):
    """Bind missing replies. Sealing an interrupted dispatch requires a stopped writer and exact keys."""
    if writers_stopped is not False and (writers_stopped is not True or not expected):
        raise ValueError("Confirm stopped writers and list the exact reserved requests")
    gaps = _gaps(path, usage, limits, excluded_scores=excluded_scores, interrupted=writers_stopped)
    if expected is not None and {row[0] for row in gaps.held} != expected:
        raise ValueError("Unresolved keys differ from the deferred requests")
    return gaps.snapshot(usage)


def check_reservations(campaign, report, selected, review, *, resume=False):
    """Recheck the sealed evidence while holding all the campaign ledger locks."""
    allowed = review["reserved_datasets"] if review else {}
    if (selected in allowed and not resume) or any(
        row["unresolved"] or row["held_usd"] for row in report["replays"].values()
    ):
        raise ValueError("Reconcile all outstanding charges for the selected dataset and replays")
    actual, skipped = {}, _Gaps()
    for item in campaign.panel:
        name = item["dataset_id"]
        usage = report["datasets"][name]
        if usage["unresolved"] or usage["held_usd"] or name in allowed:
            if name not in allowed:
                raise ValueError("Reconcile all outstanding charges before sending more requests")
            scores = allowed[name].get("excluded_scores", {})
            if not isinstance(scores, dict) or any(m != _reported_model(campaign.model) for m in scores.values()):
                raise ValueError("Reviewed score identity differs from the campaign")
            # Only a matching, previously sealed snapshot may skip an interrupted dispatch.
            gaps = _gaps(campaign.store(item), usage, campaign.limits, excluded_scores=scores, interrupted=True)
            actual[name] = gaps.snapshot(usage)
            if name == selected:
                skipped = gaps
    if actual != allowed:
        raise ValueError("Reserved requests have changed since review")
    return skipped


def unaffected(requests, skipped):
    """Exclude the reviewed keys once, never an entire dataset or an unseen question."""
    if not skipped:
        yield from requests
        return
    unseen = set(skipped)
    for request in requests:
        key = request.cache_key
        if key in skipped:
            if key not in unseen:
                raise ValueError("Duplicate reviewed request in the input stream")
            unseen.remove(key)
        else:
            yield request
    if unseen:
        raise ValueError("Reviewed request is missing from the input stream")


def _reported_model(model):
    return getattr(model, "reported_model", None) or model.model


class UnavailableHolds:
    """Bound the number of new missing replies in a single funded panel run.

    Default to gateway outages. An explicitly reviewed full queue may also
    isolate lost replies, incomplete overload errors and refusals. A further
    opt-in quarantines fully paid, narrowly inconsistent ordinal answers.
    Other inputs can proceed on interrupted tables. Pilots always stop on errors. No retries,
    write-offs or substitute answers. Every restart needs a new review.
    """

    def __init__(self, maximum, *, continue_unaffected=False, isolate_score_conflicts=False):
        if type(maximum) is not int or maximum < 1:
            raise ValueError("Choose a positive number of unavailable requests to hold")
        if type(continue_unaffected) is not bool:
            raise ValueError("Choose whether to process unaffected inputs explicitly")
        if type(isolate_score_conflicts) is not bool or (isolate_score_conflicts and not continue_unaffected):
            raise ValueError("Score isolation requires an explicit continuation for unaffected requests")
        self._isolate_scores = isolate_score_conflicts
        self._maximum = maximum
        self._continue = continue_unaffected
        self._owner = None
        self._pending = {}
        self._sealed = {}
        self._used = 0
        self._lock = Lock()

    @property
    def maximum(self):
        return self._maximum

    @property
    def options(self):
        out = {"max_gateway_holds": self.maximum}
        if self._continue:
            out["continue_unaffected"] = True
        if self._isolate_scores:
            out["isolate_score_conflicts"] = True
        return out

    def bind(self, campaign):
        plan = campaign.review["plan"]
        if (plan.get("review_scope") != "dataset" or plan.get("free_tier")
                or plan.get("provider_hard_stop") is not True or campaign.model.request_only):
            raise ValueError("Service holds require a reviewed, funded dataset queue")
        owner = (digest(campaign.review), campaign.root, campaign._continuation_digest)
        if self._owner is not None and owner != self._owner:
            raise ValueError("Use separate outage limits for different campaigns")
        self._owner = owner
        self._prior = campaign._continuation["reserved_datasets"] if campaign._continuation else {}
        self._model = _reported_model(campaign.model)
        self._limits = campaign.limits

    def may_resume(self, name):
        return self._continue and name in self._prior and name not in self._sealed

    def _record(self, key, *, kind, sha=None):
        with self._lock:
            if key in self._pending or self._used >= self.maximum:
                return False
            if sha is not None and (kind, sha) in self._pending.values():
                return False
            self._pending[key] = kind, sha
            self._used += 1
            return True

    def defer(self, key, error):
        """Keep the original reservation in place and never requeue this request."""
        from decisionlift.api import is_gateway_error

        if is_gateway_error(error, include_overload=self._continue):
            return self._record(key, kind="held")
        if self._continue:
            try:
                import httpx
            except ImportError:
                return False
            if isinstance(error, (httpx.RemoteProtocolError, httpx.ReadTimeout, httpx.ReadError)):
                return self._record(key, kind="held")
        return False

    def refusal(self, key, response):
        if not self._continue or response.get("model") != self._model:
            return False
        usage = response.get("usage")
        tokens = usage.get("input_tokens") if isinstance(usage, dict) else None
        if type(tokens) is not int or not 0 < tokens <= self._limits.max_billed_input_tokens:
            return False
        cost = tokens * self._limits.input_price_per_million / 1e6
        return _metered_refusal(response, tokens, cost, self._limits) and self._record(key, kind="refused")

    def score_conflict(self, key, response):
        """Keep a charged near miss out of both the answer cache and the retry queue."""
        if not self._isolate_scores or not isinstance(response, dict):
            return False
        usage = response.get("usage")
        tokens = usage.get("input_tokens") if isinstance(usage, dict) else None
        if type(tokens) is not int or not 0 < tokens <= self._limits.max_billed_input_tokens:
            return False
        cost = tokens * self._limits.input_price_per_million / 1e6
        if not _reviewed_score(response, tokens, cost, self._limits, self._model):
            return False
        return self._record(key, kind="score", sha=digest(response))

    def verify(self, path, dataset, usage, limits, previous):
        """Check that the exact original evidence remains alongside any new gaps."""
        with self._lock:
            if not self._pending and not previous.keys:
                return 0
            if dataset in self._sealed:
                raise ValueError("Do not revisit an interrupted dataset before reconciliation")
            scores = dict(self._prior.get(dataset, {}).get("excluded_scores", {}))
            pending = {key: sha for key, (kind, sha) in self._pending.items() if kind == "score"}
            scores.update(dict.fromkeys(pending.values(), self._model))
            gaps = _gaps(path, usage, limits, excluded_scores=scores, interrupted=True)
            new = set(gaps.rejected) - set(previous.rejected)
            if not set(previous.rejected) <= set(gaps.rejected) or {r[0]: r[-2] for r in new} != pending:
                raise ValueError("An excluded score or its request changed during extraction")
            for original, current, kind in (
                (previous.held, gaps.held, "held"), (previous.refused, gaps.refused, "refused")
            ):
                added = {key for key, (status, _) in self._pending.items() if status == kind}
                if not set(original) <= set(current) or {r[0] for r in set(current) - set(original)} != added:
                    raise ValueError("Unanswered requests changed during extraction")
            self._sealed[dataset] = gaps.snapshot(usage), len(gaps.refused) + len(gaps.rejected)
            self._pending.clear()
            return len(gaps.held)

    def review(self, prior):
        if self._pending:
            raise ValueError("Review interrupted requests from the previous dispatch first")
        original = prior["reserved_datasets"] if prior else {}
        sealed = {key: pair[0] for key, pair in self._sealed.items()}
        return {"reserved_datasets": {**original, **sealed}}

    def count(self, dataset):
        return self._sealed[dataset][0]["count"] if dataset in self._sealed else 0

    def excluded(self, dataset):
        return len(self._sealed[dataset][0].get("excluded_scores", {})) if dataset in self._sealed else 0

    def missing(self, dataset):
        return self.count(dataset) + (self._sealed[dataset][1] if dataset in self._sealed else 0)
