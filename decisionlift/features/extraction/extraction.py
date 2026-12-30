"""Opt-in extraction, persistent reservations and bounded dispatch. Nothing runs on import.

Each dataset receives a cumulative spending allocation. Reviewed policy revisions
preserve prior spending and never clear reservations. The campaign allocation sum must
be <= the owner's spending limit. Reservations and actual usage survive in the
dataset's single SQLite file; logs contain IDs/counters, never credentials or text.
A lost/ambiguous response is NOT automatically retried: billing may already have occurred.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from threading import Event, Lock

from decisionlift.core.utils import paths
from decisionlift.core.utils.events import append_event
from decisionlift.core.utils.serialization import canonical_json, digest
from decisionlift.core.utils.timing import TimingJournal
from decisionlift.features.extraction.spending import (
    committed_for_admission,
    prepare_running_balance,
    register_policy,
    running_commitment,
)
from decisionlift.features.questions.provider import (
    ScoreRoundingConflict,
    api_preview,
    pinned_jev_model,
    response_features,
)


class RejectedRetryable(RuntimeError):
    """A verified, unbilled rejection (e.g. HTTP 429); safe to retry within the attempt budget."""

    def __init__(self, message="Rate-limit rejection", retry_after_seconds=None, *, pause_status=None,
                 quota_scopes=()):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds
        # A documented unbilled response can still consume a daily allowance.
        # Such a rejection requires a new invocation, never an in-loop retry.
        self.pause_status = pause_status
        allowed = {"requests_per_day", "requests_per_minute", "tokens_per_day", "tokens_per_minute"}
        self.quota_scopes = tuple(sorted(allowed.intersection(quota_scopes)))


class ReleaseNotDispatched(RuntimeError):
    """The unbilled catalog check failed before a decision request was sent."""


class AccountCreditError(RuntimeError):
    """A payment/credit rejection; billing is unresolved until explicitly reviewed.

    TypeSafe does not document an exhausted-balance response or an unbilled guarantee.
    Recognize HTTP 402 and explicit structured credit codes conservatively. Never log
    the provider's free-form message, which could contain credentials or source text.
    """

    CODES = frozenset({
        "insufficient_credits", "insufficient_balance", "credit_balance_exhausted",
        "credits_exhausted", "out_of_credits", "payment_required", "insufficient_quota",
    })

    def __init__(self, *, http_status=None, code=None):
        super().__init__("Account payment or credit limit requires review before resuming")
        self.http_status = http_status if type(http_status) is int else None
        self.code = code if code in self.CODES else None

    @classmethod
    def structured_code(cls, body, extra_codes=frozenset()):
        """Only explicit machine-readable credit errors override a retryable status."""
        nested = body.get("error") if isinstance(body, dict) else None
        candidates = [body.get("code")] if isinstance(body, dict) else []
        if isinstance(nested, dict):
            candidates += [nested.get("code"), nested.get("type")]
        codes = cls.CODES | extra_codes
        return next((c.lower() for c in candidates
                     if isinstance(c, str) and c.lower() in codes), None)

    @classmethod
    def from_api_error(cls, error):
        code = cls.structured_code(error.body)
        if error.status == 402 or code is not None:
            return cls(http_status=error.status, code=code)
        return None


def _positive_number(value):
    """YAML booleans are never monetary amounts or account rates."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


@dataclass(frozen=True)
class ExtractionLimits:
    dataset_budget_usd: float
    input_price_per_million: float
    max_billed_input_tokens: int
    requests_per_second: float
    tokens_per_second: float
    workers: int = 1
    max_attempts: int = 3
    backoff_initial_seconds: float = 1.0
    backoff_max_seconds: float = 60.0

    def __post_init__(self):
        positive = (
            self.dataset_budget_usd,
            self.input_price_per_million,
            self.requests_per_second,
            self.tokens_per_second,
            self.backoff_initial_seconds,
            self.backoff_max_seconds,
        )
        if not all(map(_positive_number, positive)):
            raise ValueError("Explicit positive budget, verified price and account rates required")
        if any(
            not isinstance(v, int) or isinstance(v, bool) or v < 1
            for v in (self.max_billed_input_tokens, self.workers, self.max_attempts)
        ):
            raise ValueError("Token bound, workers and attempt budget must be positive integers")


def campaign_limits(cfg):
    """Validate the aggregate approved allocation before opening any transport."""
    review = cfg["live_extraction"]
    allocation = review["dataset_budget_allocations_usd"]
    ceiling = review["campaign_spending_limit_usd"]
    if not allocation or not _positive_number(ceiling):
        raise ValueError("An explicit campaign limit and dataset allocations are required")
    if not all(map(_positive_number, allocation.values())):
        raise ValueError("Each dataset allocation must be positive")
    if sum(allocation.values()) > ceiling + 1e-12:
        raise ValueError("Dataset allocations exceed the campaign spending limit")
    if review.get("owner_budget_eur") is not None:
        rate = review.get("usd_per_eur")
        euros = review["owner_budget_eur"]
        if (not _positive_number(rate) or not _positive_number(euros)
                or not review.get("exchange_rate_evidence")):
            raise ValueError("Verify EUR-to-USD conversion before spending the owner's euro budget")
        if ceiling > euros * rate + 1e-12:
            raise ValueError("USD campaign limit exceeds the approved euro budget")
    return {
        dataset: ExtractionLimits(
            budget,
            cfg["cost"]["input_price_per_million"],
            review["max_billed_input_tokens_per_attempt"],
            review["requests_per_second"],
            review["input_tokens_per_second"],
            workers=review["workers"],
        )
        for dataset, budget in allocation.items()
    }


class RateGate:
    """Non-bursting request gate; share ONE instance across concurrent datasets.

    Default pacing uses the full billing-token upper bound. An explicitly reviewed
    faster mode lets the server enforce TPS, with shared rejection backoff. This does
    not lower the monetary reservation or turn a character estimate into a token bound.
    """

    # On Windows with Python 3.12, monotonic() can advance in 15.625 ms ticks.
    # perf_counter() measures the same intervals with sub-millisecond precision.
    def __init__(self, limits, *, sleep=time.sleep, clock=time.perf_counter,
                 provider_enforced_tokens=False):
        self.interval = 1 / limits.requests_per_second
        if not provider_enforced_tokens:
            self.interval = max(self.interval, limits.max_billed_input_tokens / limits.tokens_per_second)
        self.sleep, self.clock = sleep, clock
        self.lock, self.next_start = Lock(), 0.0

    def acquire(self, *, stopped=None):
        while True:
            if stopped is not None and stopped():
                return
            with self.lock:
                now = self.clock()
                delay = self.next_start - now
                if delay <= 0:
                    self.next_start = now + self.interval
                    return
            # A different worker can extend Retry-After while we wait.
            self.sleep(min(delay, 0.25) if stopped is not None and self.sleep is time.sleep else delay)

    def defer(self, seconds):
        """Share server backoff across workers instead of each continuing to dispatch."""
        with self.lock:
            self.next_start = max(self.next_start, self.clock() + seconds)


class TypeSafeTransport:
    """Documentation-verified SDK wrapper, still requiring an authorized live pilot.

    Internal SDK retries are off. Imports/key access occur ONLY after the opt-in
    and readiness checks. Auth/model setup may itself contact the provider.
    """

    def __init__(self, cfg, *, allow_network=False):
        review = cfg.get("live_extraction", {})
        required = (
            "pilot_authorized",
            "account_limits_verified",
            "billing_bound_verified",
            "context_policy_reviewed",
            "price_verified",
        )
        if allow_network is not True or review.get("enabled") is not True:
            raise RuntimeError("Network extraction is disabled")
        if not all(review.get(k) is True for k in required):
            raise ValueError("Live extraction readiness checks are incomplete")
        campaign_limits(cfg)
        self.model = pinned_jev_model(cfg["jev"])
        from typesafe_sdk import RetryPolicy, TypeSafeClient

        from decisionlift.features.extraction.auth import api_key

        self.client = TypeSafeClient(
            api_key=api_key(),
            base_url="https://api.typesafe.ai",
            model=self.model,
            retry=RetryPolicy(max_retries=0, timeout=60),
        )

    def evaluate(self, request):
        from typesafe_sdk import TypeSafeAPIError

        body = api_preview(request)
        if body["model"] != self.model:
            raise ValueError("Transport and request model pins differ")
        try:
            result = self.client.system_one(body["state"], body["questions"])
        except TypeSafeAPIError as exc:
            credit_error = AccountCreditError.from_api_error(exc)
            if credit_error is not None:
                raise credit_error from exc
            # Only a known rejected request is retried; unknown billing stays reserved.
            if exc.status == 429:
                retry_after = (getattr(exc, "headers", None) or {}).get("retry-after")
                try:
                    delay = float(retry_after) if retry_after else None
                    if delay is not None and (not math.isfinite(delay) or delay < 0):
                        delay = None
                except (TypeError, ValueError):
                    delay = None
                raise RejectedRetryable("Rate-limit rejection", retry_after_seconds=delay) from exc
            raise
        return result.raw_http_response.json()

    def close(self):
        self.client.close()


class _DispatchStop:
    """Share one run's stop reason. An uncertain payment always takes precedence."""

    def __init__(self):
        self._lock = Lock()
        self._reason = None
        self.cause = None

    def set(self, status=None):
        with self._lock:
            # A waiting worker can observe the shared flag before the failing worker
            # returns. Prefer the first concrete failure over a stop echo or budget cap.
            if (self._reason is None or
                    (self.cause in {"account_stopped", "budget_stop"}
                     and status not in {None, "account_stopped", "budget_stop"})):
                self.cause = status or "interrupted"
                self._reason = "budget_stop" if status == "budget_stop" else "account_stopped"

    def reason(self):
        with self._lock:
            return self._reason


class DatasetExtractor:
    def __init__(
        self,
        cache,
        client,
        limits,
        *,
        gate=None,
        validate_context=None,
        sleep=time.sleep,
        phase="feature_creation",
        policy_revision_manifest=None,
        campaign_available_usd=None,
        fast_admission=False,
        defer_missing=None,
        defer_refusal=None,
        defer_score_conflict=None,
        timings=None,
        log=None,
    ):
        if cache.dataset_id is None:
            raise ValueError("Extraction requires a dataset-bound cache")
        if validate_context is None:
            raise ValueError("Supply a reviewed context validator; no silent truncation")
        self.cache, self.client, self.limits = cache, client, limits
        self.available_usd = (limits.dataset_budget_usd if campaign_available_usd is None else
                              min(limits.dataset_budget_usd, campaign_available_usd))
        self.gate = gate or RateGate(limits)
        self.validate_context = validate_context
        self.defer_missing = defer_missing
        self.defer_refusal = defer_refusal
        self.defer_score_conflict = defer_score_conflict
        self.sleep = sleep
        self.account_stopped = Event()
        self.stop_details = None
        self._stop_lock = Lock()
        self._response_models = {}
        self._response_models_lock = Lock()
        self.session_id = uuid.uuid4().hex
        self.timings = timings or TimingJournal("jev", phase=phase, run_id=self.session_id)
        # Another hosted provider passes its own log so the Jev dataset log stays Jev-only.
        self.log = log or paths.logs_dir(phase) / "extraction" / f"{cache.dataset_id}.log"
        self.policy_sha256 = register_policy(
            cache, limits, revision_manifest=policy_revision_manifest, stage=phase
        )
        self._max_pending = limits.workers
        self._commitment = committed_for_admission
        if fast_admission:
            prepare_running_balance(cache)
            self._commitment = running_commitment

    def _observe_model(self, source, response):
        model = response.get("model")
        key = (source, model if isinstance(model, str) and model else None)
        with self._response_models_lock:
            self._response_models[key] = self._response_models.get(key, 0) + 1

    def observed_response_models(self):
        """Count actual server model IDs separately for newly received and reused replies."""
        with self._response_models_lock:
            return [
                {"source": source, "reported_model": model, "count": count}
                for (source, model), count in sorted(self._response_models.items(),
                                                      key=lambda item: (item[0][0], item[0][1] or ""))
            ]

    def _stop_account(self, request, error=None):
        self.account_stopped.set()
        with self._stop_lock:
            if self.stop_details is None:
                self.stop_details = {
                    "reason": "account_credit_or_payment_required",
                    "request_key": request.cache_key,
                    "http_status": error.http_status if error else None,
                    "provider_code": error.code if error else None,
                    "billing": "unresolved_reservation_preserved",
                    "next_action": "Check balance and billing, reconcile the blocked request, then resume",
                }
                append_event(self.log, "account_stopped", **self.stop_details)

    def _release_unsent(self, request, reason="account_stopped"):
        """Release only this worker's reservation for a call that never reached dispatch."""
        with self.cache._connect() as db:
            cursor = db.execute(
                "UPDATE extraction_jobs SET status='pending',reserved_usd=0,"
                "attempts=attempts-1,owner_session=NULL WHERE request_key=? "
                "AND status='sending' AND owner_session=? AND attempts>0",
                (request.cache_key, self.session_id),
            )
            if cursor.rowcount != 1:
                raise RuntimeError("Cannot release an unsent reservation no longer owned by this worker")
        append_event(self.log, reason + "_before_dispatch", request_key=request.cache_key)
        return reason

    @property
    def _reservation(self):
        return self.limits.max_billed_input_tokens * self.limits.input_price_per_million / 1e6

    def _limit_pending(self, remaining):
        """Narrow the queue as a grant runs out. Only _reserve can admit a call."""
        # In-flight requests can tie up much more credit than they ultimately
        # cost. Let them finish before a temporary shortage stops the queue.
        # Updates run under the ledger's writer lock or before workers start.
        if self._max_pending > 1 and self._reservation > 0 and remaining < self._max_pending * self._reservation:
            self._max_pending = max(1, math.floor(max(0, remaining) / self._reservation))

    def _reserve(self, request):
        reservation = self._reservation
        with self.cache._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            active = db.execute("SELECT settings_json FROM extraction_policy WHERE id=1").fetchone()
            if not active or digest(json.loads(active[0])) != self.policy_sha256:
                raise ValueError("Spending policy changed; restart this extractor before dispatch")
            db.execute(
                "INSERT OR IGNORE INTO extraction_jobs(request_key,request_json,status) VALUES (?,?,'pending')",
                (request.cache_key, request.to_json()),
            )
            self.cache._trace(db, request, "verified_response")
            status, attempts, owner = db.execute(
                "SELECT status,attempts,owner_session FROM extraction_jobs WHERE request_key=?",
                (request.cache_key,),
            ).fetchone()
            if status == "sending":
                return "in_flight_reuse" if owner == self.session_id else "ambiguous"
            if status != "pending":
                return status
            if attempts >= self.limits.max_attempts:
                return "attempt_limit"
            committed = self._commitment(db)
            if committed + reservation > self.available_usd + 1e-12:
                return "budget_stop"
            self._limit_pending(self.available_usd - committed - reservation)
            db.execute(
                "UPDATE extraction_jobs SET status='sending',attempts=attempts+1,reserved_usd=?,owner_session=?,policy_sha256=? WHERE request_key=?",
                (reservation, self.session_id, self.policy_sha256, request.cache_key),
            )
        return "claimed"

    def _update(self, request, status, *, response=None, error=None, rejected=False, release_evidence=None):
        tokens = None
        if response is not None:
            usage = response.get("usage")
            tokens = usage.get("input_tokens") if isinstance(usage, dict) else None
            if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
                tokens = None
                status = "ambiguous_usage"
        with self.cache._connect() as db:
            if tokens is not None:
                db.execute(
                    "UPDATE extraction_jobs SET reserved_usd=0,spent_usd=spent_usd+?,input_tokens=COALESCE(input_tokens,0)+? WHERE request_key=?",
                    (tokens * self.limits.input_price_per_million / 1e6, tokens, request.cache_key),
                )
            elif rejected:
                db.execute(
                    "UPDATE extraction_jobs SET reserved_usd=0 WHERE request_key=?",
                    (request.cache_key,),
                )
            db.execute(
                "UPDATE extraction_jobs SET status=?,raw_response_json=COALESCE(?,raw_response_json),"
                "release_evidence_json=COALESCE(?,release_evidence_json),error_type=? WHERE request_key=?",
                (
                    status,
                    canonical_json(response) if response is not None else None,
                    canonical_json(release_evidence) if release_evidence is not None else None,
                    error,
                    request.cache_key,
                ),
            )
        append_event(
            self.log,
            status,
            request_key=request.cache_key,
            input_tokens=tokens,
            error_type=error,
            policy_sha256=self.policy_sha256,
        )
        return status

    def _check_billing_bound(self, request, tokens):
        if tokens is not None and tokens > self.limits.max_billed_input_tokens:
            self.account_stopped.set()
            self._update(request, "billing_bound_exceeded", error="BillingBoundViolation")
            raise RuntimeError("Verified billing-token bound was exceeded; stop extraction")

    @staticmethod
    def _catalog_checker(settings):
        # A backend may require per-reply release evidence (hosted Liquid's model-list check).
        from decisionlift.core.registry import discover

        backend = discover("hosted").get(settings.get("provider"))
        catalog_matches = getattr(backend, "release_check", None)
        checked = getattr(backend, "release_checked_mappings", None)
        if callable(catalog_matches) and (checked is None or settings.get("api_mapping_version") in checked):
            return catalog_matches
        return None

    def _verify_saved_review(self, request, response):
        """A provider cannot attach a billing exception to its own answer."""
        if "decisionlift_usage_review" not in response:
            return
        return self._confirmed_tokens(request, response, reviewed=True)

    def _confirmed_tokens(self, request, response, *, reviewed, fallback=None):
        """Use one verified attempt's count. The ledger row includes earlier paid attempts."""
        from decisionlift.features.extraction.spending import verified_recoveries

        saved = canonical_json(response)
        with self.cache._connect() as db:
            for record in verified_recoveries(db):
                approval, after = record["approval"], record["after"]
                if (approval["action"] == "reconcile_billing" and after["request_key"] == request.cache_key
                        and after["raw_response_json"] == saved and after["status"] == "received"
                        and (not reviewed or approval.get("release_saved_answer") is True)):
                    return approval.get("input_tokens")
        if reviewed:
            raise ValueError("Missing or inconsistent review of saved provider usage")
        return fallback

    def saved_input_tokens(self, request, response, *, fallback=None):
        """Recover a stored response's metering without rewriting the native reply or calling a model."""
        if "decisionlift_usage_review" in response:
            return self._verify_saved_review(request, response)
        usage = response.get("usage")
        tokens = usage.get("input_tokens") if isinstance(usage, dict) else None
        if type(tokens) is int and tokens >= 0:
            return tokens
        return self._confirmed_tokens(request, response, reviewed=False, fallback=fallback)

    def evaluate(self, request, *, dispatch_stop=None):
        def stop_reason():
            if self.account_stopped.is_set():
                return "account_stopped"
            return dispatch_stop.reason() if dispatch_stop is not None else None

        settings = json.loads(request.settings_json)
        catalog_matches = self._catalog_checker(settings)
        needs_catalog = catalog_matches is not None
        cached = self.cache.get(request, kind="verified_response")
        if cached is not None:
            if needs_catalog or self._commitment is running_commitment:
                with self.cache._connect() as db:
                    row = db.execute(
                        "SELECT release_evidence_json,raw_response_json,status,reserved_usd "
                        "FROM extraction_jobs WHERE request_key=?", (request.cache_key,),
                    ).fetchone()
                if needs_catalog and not catalog_matches(settings, json.loads(row[0]) if row and row[0] else None):
                    return "release_unverified"
                if self._commitment is running_commitment and (
                    not row or row[2] not in {"completed", "received", "invalid_response"}
                    or row[3] or row[1] != canonical_json(cached)
                ):
                    raise ValueError("Verified response differs from the original hosted reply")
            self._verify_saved_review(request, cached)
            self._observe_model("cache_hit", cached)
            response_features(request, cached)
            # If a process stopped between publishing the verified response and
            # marking its paid job complete, finish that same job without a call.
            with self.cache._connect() as db:
                db.execute(
                    "UPDATE extraction_jobs SET status='completed',error_type=NULL "
                    "WHERE request_key=? AND status IN ('received','invalid_response') "
                    "AND reserved_usd=0 AND raw_response_json=?",
                    (request.cache_key, canonical_json(cached)),
                )
            append_event(self.log, "cache_hit", request_key=request.cache_key)
            self.timings.record("cache_reuse", dataset_id=self.cache.dataset_id,
                                item_keys=[request.cache_key])
            return "cache_hit"
        with self.cache._connect() as db:
            saved = db.execute(
                "SELECT status,raw_response_json,error_type,release_evidence_json,input_tokens FROM extraction_jobs WHERE request_key=?",
                (request.cache_key,),
            ).fetchone()
        if saved and saved[0] == "ambiguous" and saved[2] == "AccountCreditError":
            self._stop_account(request)
            return "ambiguous"
        if saved and saved[0] in {"received", "completed", "invalid_response"} and saved[1]:
            # A crash after recording usage/raw response must not require another paid call.
            # Revalidate a paid response after a decoder fix; never dispatch it again.
            response = json.loads(saved[1])
            tokens = self.saved_input_tokens(request, response, fallback=saved[4])
            self._check_billing_bound(request, tokens)
            self._observe_model("saved_reply", response)
            if needs_catalog and not catalog_matches(settings, json.loads(saved[3]) if saved[3] else None):
                return self._update(request, "release_unverified")
            try:
                response_features(request, response)
            except Exception as exc:
                self.account_stopped.set()
                error = "ValueError" if isinstance(exc, ScoreRoundingConflict) else type(exc).__name__
                return self._update(request, "invalid_response", error=error)
            # Storage failures (locked/full store, identity conflict) are not model
            # failures: they propagate; the paid raw response stays saved for recovery.
            self.cache.put(request, response, kind="verified_response")
            self._update(request, "completed")
            self.timings.record("recovered_response", dataset_id=self.cache.dataset_id,
                                item_keys=[request.cache_key])
            return "recovered_response"
        if self.client is None:
            raise ValueError("Offline recovery needs a previously received reply")
        api_preview(request)
        self.validate_context(request)  # Fails BEFORE reserving money or calling a client.
        for attempt in range(self.limits.max_attempts):
            if reason := stop_reason():
                return reason
            status = self._reserve(request)
            if status != "claimed":
                append_event(self.log, status, request_key=request.cache_key)
                return status
            started = None
            try:
                with self.timings.measure("rate_limit_wait", dataset_id=self.cache.dataset_id):
                    if isinstance(self.gate, RateGate):
                        self.gate.acquire(stopped=stop_reason)
                    else:
                        self.gate.acquire()
                if reason := stop_reason():
                    return self._release_unsent(request, reason)
                append_event(
                    self.log,
                    "request_started",
                    request_key=request.cache_key,
                    policy_sha256=self.policy_sha256,
                )
                if reason := stop_reason():
                    return self._release_unsent(request, reason)
                started = time.perf_counter()
                response = self.client.evaluate(request)
                if not isinstance(response, dict):
                    raise ValueError("Expected a JSON object in a paid response")
                # Reject NaN and infinity inside the ambiguous-dispatch guard.
                canonical_json(response)
                seconds = time.perf_counter() - started
            except ReleaseNotDispatched:
                return self._release_unsent(request, "release_unverified")
            except AccountCreditError as exc:
                self._stop_account(request, exc)
                # A top-up alone must never silently repay an uncertain attempt.
                status = self._update(request, "ambiguous", error="AccountCreditError")
                if started is not None:
                    self.timings.record(
                        "api_request", dataset_id=self.cache.dataset_id,
                        item_keys=[request.cache_key], seconds=time.perf_counter() - started,
                        error_type="AccountCreditError",
                    )
                return status
            except RejectedRetryable as exc:
                if exc.pause_status is not None:
                    self.account_stopped.set()
                self._update(request, "pending", rejected=True, error="RejectedRetryable")
                self.timings.record(
                    "api_request", dataset_id=self.cache.dataset_id,
                    item_keys=[request.cache_key], seconds=time.perf_counter() - started,
                    error_type=type(exc).__name__,
                )
                if exc.pause_status is not None:
                    append_event(self.log, "quota_stop", request_key=request.cache_key,
                                 http_status=exc.pause_status, quota_scopes=exc.quota_scopes,
                                 retry_after_seconds=exc.retry_after_seconds)
                    return "quota_stop"
                delay = min(
                    self.limits.backoff_max_seconds,
                    self.limits.backoff_initial_seconds * 2**attempt,
                )
                if exc.retry_after_seconds is not None:
                    delay = max(delay, exc.retry_after_seconds)
                if callable(getattr(self.gate, "defer", None)):
                    self.gate.defer(delay)
                elif attempt + 1 < self.limits.max_attempts:
                    if self.sleep is time.sleep:
                        deadline = time.monotonic() + delay
                        while (remaining := deadline - time.monotonic()) > 0 and not stop_reason():
                            self.account_stopped.wait(min(remaining, 0.25))
                    else:
                        self.sleep(delay)
                continue
            except Exception as exc:
                # The optional study policy may isolate a missing service reply.
                # It cannot release the reservation or make this key retryable.
                if dispatch_stop is not None and (self.defer_missing is None or started is None):
                    dispatch_stop.set()
                if started is None:
                    self._release_unsent(request, "failed")
                    raise
                status = self._update(request, "ambiguous", error=type(exc).__name__)
                http_status = getattr(exc, "status", None)
                if type(http_status) is int:
                    append_event(self.log, "api_error", request_key=request.cache_key,
                                 http_status=http_status, error_type=type(exc).__name__)
                if started is not None:
                    self.timings.record(
                        "api_request", dataset_id=self.cache.dataset_id,
                        item_keys=[request.cache_key], seconds=time.perf_counter() - started,
                        error_type=type(exc).__name__,
                    )
                if self.defer_missing is not None and self.defer_missing(request.cache_key, exc):
                    if status != "ambiguous":
                        raise RuntimeError("Only a missing response can remain on hold") from None
                    self.gate.defer(10)
                    return "unavailable_held"
                if dispatch_stop is not None:
                    dispatch_stop.set()
                return status
            release_evidence = getattr(response, "release_evidence", None)
            status = "release_unverified" if needs_catalog and not catalog_matches(settings, release_evidence) else "received"
            status = self._update(request, status, response=response, release_evidence=release_evidence)
            if status in {"ambiguous_usage", "release_unverified"}:
                self.account_stopped.set()
            self._observe_model("api_reply", response)
            # Preserve the paid raw response/accounting BEFORE writing optional timing evidence.
            self.timings.record("api_request", dataset_id=self.cache.dataset_id,
                                item_keys=[request.cache_key], seconds=seconds)
            if status == "ambiguous_usage":
                return status
            self._check_billing_bound(request, response["usage"]["input_tokens"])
            if status == "release_unverified":
                return status
            try:
                if "decisionlift_usage_review" in response:
                    raise ValueError("A provider cannot return a local review")
                response_features(request, response)
            except Exception as exc:
                # Preserve the ledger's validation error category, including on old readers.
                conflict = isinstance(exc, ScoreRoundingConflict)
                self._update(request, "invalid_response", error="ValueError" if conflict else type(exc).__name__)
                if (conflict and self.defer_score_conflict is not None
                        and self.defer_score_conflict(request.cache_key, response)):
                    return "score_held"
                if (type(exc) is ValueError and self.defer_refusal is not None
                        and self.defer_refusal(request.cache_key, response)):
                    return "refusal_held"
                self.account_stopped.set()
                return "invalid_response"
            # Storage failures propagate (see recovery above); never "invalid_response".
            self.cache.put(request, response, kind="verified_response")
            return self._update(request, "completed")
        return "attempt_limit"

    _STOP_STATUSES = frozenset({
        "quota_stop",
        "budget_stop",
        "account_stopped",
        "ambiguous",
        "ambiguous_usage",
        "billing_bound_exceeded",
        "invalid_response",
        "release_unverified",
        "sending",
        "attempt_limit",
        "resolved_no_response",
    })

    def _dispatch(self, request, stop):
        # Signal waiting workers immediately, before the coordinator consumes the future.
        try:
            status = self.evaluate(request, dispatch_stop=stop)
        except BaseException:
            stop.set()
            raise
        if status in self._STOP_STATUSES:
            stop.set(status)
        return status

    def _reuse_completed(self, iterator):
        """Check already published answers in bounded batches on a locked campaign ledger.

        Buffer a few settled requests awaiting retry in input order. This keeps
        later cache hits on the same batched integrity check. Stop at new work,
        unresolved charges, provider-specific checks or the buffer limit. Only
        the usual dispatch path can reserve, recover or retry an answer.
        """
        from itertools import chain

        with self.cache._connect() as db:
            remaining = db.execute(
                "SELECT COUNT(*) FROM extraction_jobs WHERE status='completed'"
            ).fetchone()[0]
        # Repeatedly writing every key at each restart can dwarf the actual jobs.
        # The digest and any pending offsets identify the exact reused inputs.
        sequence = hashlib.sha256()
        pending, offsets = [], []
        pending_size = reused = 0
        while remaining:
            batch = []
            size = 0
            for request in iterator:
                batch.append(request)
                size += len(request.payload_json)
                if len(batch) >= min(128, remaining) or size >= 1_000_000:
                    break
            if not batch:
                break
            marks = ",".join("?" for _ in batch)
            with self.cache._connect() as db:
                records = dict(db.execute(
                    "SELECT request_key,raw_response_json FROM extraction_jobs "
                    "WHERE reserved_usd=0 AND ((status='completed' AND raw_response_json IS NOT NULL) "
                    "OR (status='pending' AND attempts=0 AND raw_response_json IS NULL)) "
                    f"AND request_key IN ({marks})", [r.cache_key for r in batch],
                ))
            prefix = []
            for request in batch:
                if request.cache_key not in records or self._catalog_checker(json.loads(request.settings_json)) is not None:
                    break
                prefix.append(request)
            keys = []
            prior_pending = len(pending)
            if prefix:
                hits = [r for r in prefix if records[r.cache_key] is not None]
                replies = self.cache.get_many(hits, record_origins=True) if hits else {}
                for request in prefix:
                    key = request.cache_key
                    if records[key] is None:  # Pending, unreserved and never reused as an answer.
                        if len(pending) >= 64 or pending_size + len(request.payload_json) > 1_000_000:
                            break
                        offsets.append(reused + len(keys) + len(pending))
                        pending.append(request)
                        pending_size += len(request.payload_json)
                        continue
                    if key not in replies:
                        break  # Replay the stored raw response through the normal recovery path.
                    answer = replies[key]
                    if canonical_json(answer) != records[key]:
                        raise ValueError("Verified response differs from the original hosted reply")
                    self._verify_saved_review(request, answer)
                    response_features(request, answer)
                    self._observe_model("cache_hit", answer)
                    keys.append(key)
                sequence.update("".join(keys).encode("ascii"))
                reused += len(keys)
                remaining -= len(keys)
            consumed = len(keys) + len(pending) - prior_pending
            if consumed < len(batch):
                iterator = chain(batch[consumed:], iterator)
                break
        if reused:
            evidence = (dict(reused_keys_sha256=sequence.hexdigest(), pending_offsets=offsets)
                        if offsets else dict(prefix_keys_sha256=sequence.hexdigest()))
            append_event(self.log, "cache_reuse", dataset_id=self.cache.dataset_id, items=reused, **evidence)
            self.timings.record("cache_reuse", dataset_id=self.cache.dataset_id, items=reused)
        return reused, chain(pending, iterator) if pending else iterator

    def run(self, requests):
        """Bound queued futures by worker count; accept a streaming request iterator."""
        try:
            return self._run_workers(requests)
        except BaseException as error:
            # The executor has drained, including other workers that received a
            # paid answer after the first exception. Preserve their timing too.
            try:
                append_event(self.log, "dispatch_failed", error_type=type(error).__name__,
                             timing=self.timings.write_summary())
            except Exception as secondary:
                error.add_note(f"Could not finish the dispatch audit ({type(secondary).__name__})")
            raise

    def _run_workers(self, requests):
        iterator = iter(requests)
        stop = _DispatchStop()
        counts = {}
        if self._max_pending > 1:
            with self.cache._connect() as db:
                self._limit_pending(self.available_usd - self._commitment(db))
        if self._commitment is running_commitment:
            reused, iterator = self._reuse_completed(iterator)
            if reused:
                counts["cache_hit"] = reused
        with ThreadPoolExecutor(max_workers=self.limits.workers) as pool:
            pending = set()
            exhausted = False
            try:
                while pending or not exhausted:
                    while not exhausted and stop.reason() is None and len(pending) < self._max_pending:
                        try:
                            pending.add(pool.submit(self._dispatch, next(iterator), stop))
                        except StopIteration:
                            exhausted = True
                    if not pending:
                        break
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        status = future.result()
                        counts[status] = counts.get(status, 0) + 1
            except BaseException:
                stop.set()
                raise
        append_event(self.log, "dispatch_finished", counts=counts, stop_cause=stop.cause,
                     timing=self.timings.write_summary())
        return counts


if __name__ == "__main__":
    from decisionlift.features.extraction.hosted import main

    raise SystemExit(main())
