"""The shared guarded client of hosted (API) decision models.

A hosted model plug-in subclasses `HostedClient` and sets `credentials` (and usually
`endpoint`); `evaluate(request)` posts the offline request body (`provider.api_preview`) and
returns the provider's JSON reply. Everything that touches money is shared and lives in
`decisionlift.features.extraction.extraction.DatasetExtractor`, which `extract` wires up:

* deterministic request identity: the response-store key of the label-free payload and the
  pinned settings (`IntendedRequest.cache_key`); keys are never part of it;
* batching with bounded workers and a resumable response store (cache hits and saved paid
  replies are reused, never re-sent);
* a persistent spending ledger with a pre-dispatch reservation per attempt, dataset and
  campaign budget guards and an attempt budget;
* a shared non-bursting rate gate and exponential backoff for VERIFIED unbilled rejections
  (`retryable_statuses`, e.g. HTTP 429) honouring `Retry-After`. Ambiguous attempts keep
  their reservations for review, even in a queue that can process unrelated requests;
* payment/credit rejections (`credit_statuses`/`credit_codes`) stop the whole campaign.

`HostedClient` adds the transport-level pieces: credential resolution (see `credentials`),
an injectable HTTP transport (tests use a fake; nothing here opens a socket until a real
`UrllibHttp` request is made), error mapping that never retains provider free-form text, and a
`repr` that never shows the key.

To serve an open model through an OpenAI-compatible chat endpoint, subclass `HostedClient`,
build the provider body in your backend's `request_body`, and translate the reply (for
example token log-probabilities of the answer labels) in the backend's `decode_response` into
the shared answer schema; DecisionLift then decodes, validates and stores it like any other
hosted model. Such a route declares `serves="<open-weight model name>"`.
"""

from __future__ import annotations

import http.client
import json
import math
import urllib.error
import urllib.request
from threading import local

from decisionlift.core.interfaces import CredentialSpec
from decisionlift.core.utils.serialization import canonical_json
from decisionlift.models.decision.hosted.key_resolution import bearer_headers, resolve_api_key


class HostedAPIError(RuntimeError):
    """A non-success response. The provider's free-form message is never retained."""

    def __init__(self, status, code=None, provider="Hosted", *, incomplete_overload=False):
        super().__init__(f"{provider} API returned HTTP {status}")
        self.status = status if type(status) is int else None
        self.incomplete_overload = incomplete_overload is True and self.status == 529
        self.code = code if isinstance(code, str) and code.isidentifier() else None


def _incomplete_overload(body) -> bool:
    """A missing or detail-only overload can be held, never treated as a free retry."""
    if body is None or body == {}:
        return True
    if not isinstance(body, dict) or set(body) != {"detail"} or not isinstance(body["detail"], str):
        return False
    detail = body["detail"].casefold()
    return "overload" in detail and not any(word in detail for word in (
        "usage", "answer", "token", "charg", "cost", "bill", "payment", "quota", "credit", "account",
    ))


def is_gateway_error(error: BaseException, *, include_overload=False) -> bool:
    """Identify an interrupted response without assuming the request was free."""
    return type(error) is HostedAPIError and (
        error.status in (502, 503, 504) or (include_overload is True and error.incomplete_overload)
    )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class _IPv4HTTPSHandler(urllib.request.HTTPSHandler):
    """Bind the client socket, leaving the hostname, TLS and request intact."""

    def https_open(self, req):
        return self.do_open(
            http.client.HTTPSConnection, req, context=self._context, source_address=("0.0.0.0", 0)
        )


class PacedHttp:
    """Apply one shared request-rate gate to all calls, including release checks."""
    def __init__(self, http, gate):
        self.http = http
        self.gate = gate

    def request(self, *args, **kwargs):
        self.gate.acquire()
        return self.http.request(*args, **kwargs)

    def close(self):
        self.http.close()


class UrllibHttp:
    """Minimal stdlib transport; tests inject a fake with the same `request` method."""

    def __init__(self, timeout=60, *, ipv4=False):
        if type(ipv4) is not bool:
            raise TypeError("ipv4 must be a boolean")
        self.timeout = timeout
        self._handlers = (_NoRedirect, _IPv4HTTPSHandler) if ipv4 else (_NoRedirect,)
        self._workers = local()

    def request(self, method, url, headers, body=None):
        if not url.lower().startswith("https://"):
            raise ValueError("Hosted credentials require HTTPS")
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        # Reuse the HTTPS handler and its trust store on this worker only. Each
        # invocation still owns a new request, connection and response stream.
        if not hasattr(self._workers, "opener"):
            self._workers.opener = urllib.request.build_opener(*self._handlers)
        try:
            with self._workers.opener.open(req, timeout=self.timeout) as response:
                return response.status, {k.lower(): v for k, v in response.headers.items()}, response.read()
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, {k.lower(): v for k, v in (exc.headers or {}).items()}, exc.read()

    def close(self):
        self._workers = local()


def error_code(body):
    """A structured lower-case `error.code` of a JSON error body, else None."""
    try:
        error = json.loads(body).get("error")
    except (ValueError, AttributeError, TypeError):
        return None
    code = error.get("code") if isinstance(error, dict) else None
    return code.lower() if isinstance(code, str) else None


def retry_after(headers):
    try:
        delay = float(headers.get("retry-after"))
    except (TypeError, ValueError):
        return None
    return delay if math.isfinite(delay) and delay >= 0 else None


class HostedClient:
    """Base of a guarded hosted transport: `evaluate(request) -> reply`, `close()`.

    Subclasses set `credentials` and `endpoint` and may override `request_body`,
    `check_request` or `evaluate`. `retryable_statuses` must list only statuses a pilot has
    verified to be unbilled; the default treats every failure as an ambiguous stop.
    """

    provider_label = "Hosted"
    credentials: CredentialSpec | None = None
    endpoint: str | None = None
    retryable_statuses: frozenset = frozenset()
    unbilled_pause_statuses: frozenset = frozenset()
    credit_statuses: frozenset = frozenset({402})
    credit_codes: frozenset = frozenset()
    error_class = HostedAPIError

    def __init__(self, *, allow_network=False, http=None):
        if allow_network is not True:
            raise RuntimeError("Network extraction is disabled")
        self.http = http or UrllibHttp()
        self._headers = None

    def authorize(self, *, api_key=None, local_path=None):
        """Resolve the key (standard order) only after every readiness gate has passed."""
        if self.credentials is None:
            raise ValueError("This hosted client declares no credentials")
        key = resolve_api_key(self.credentials, api_key=api_key, local_path=local_path)
        self._headers = bearer_headers(key)

    def headers(self) -> dict:
        if self._headers is None:
            raise RuntimeError("Authorize the client before sending a request")
        return dict(self._headers)

    def __repr__(self):
        return f"{type(self).__name__}(endpoint={self.endpoint!r}, authorized={self._headers is not None})"

    def request_body(self, request) -> dict:
        from decisionlift.features.questions.provider import api_preview

        return api_preview(request)

    def check_request(self, request, body) -> None:
        """Refuse before dispatch when the request does not match the transport's pins."""

    def quota_scopes(self, body):
        """Return confirmed limit categories only. No raw error messages reach the log."""
        return ()

    def raise_for_status(self, status, headers, raw):
        from decisionlift.features.extraction.extraction import (
            AccountCreditError,
            RejectedRetryable,
        )

        try:
            body = json.loads(raw)
        except (ValueError, TypeError):
            body = None
        credit = AccountCreditError.structured_code(body, self.credit_codes)
        if status in self.credit_statuses or credit is not None:
            raise AccountCreditError(http_status=status, code=credit)
        code = error_code(raw)
        # Keep the reservation if a normally free rejection carries billing data.
        if status in self.unbilled_pause_statuses or status in self.retryable_statuses:
            if status >= 500 and (not isinstance(body, dict) or not body.get("error")):
                # A known overload status without the provider's error envelope
                # is never proof of a free rejection. Keep the whole reservation.
                interrupted = status in self.retryable_statuses and _incomplete_overload(body)
                raise HostedAPIError(
                    status, code, self.provider_label, incomplete_overload=interrupted
                )
            if isinstance(body, dict) and any(
                data.get(field) is not None
                for data in (body, body.get("error")) if isinstance(data, dict)
                for field in ("usage", "charge", "cost", "input_tokens", "charged_usd", "answers")
            ):
                raise HostedAPIError(status, code, self.provider_label)
        if status in self.unbilled_pause_statuses:
            raise RejectedRetryable("Unbilled quota rejection", pause_status=status,
                                    retry_after_seconds=retry_after(headers), quota_scopes=self.quota_scopes(body))
        if status in self.retryable_statuses:
            raise RejectedRetryable("Rate or capacity rejection", retry_after_seconds=retry_after(headers))
        if self.error_class is HostedAPIError:
            raise HostedAPIError(status, code, self.provider_label)
        raise self.error_class(status, code)

    def post(self, body: dict):
        return self.http.request("POST", self.endpoint, self.headers(), canonical_json(body).encode("utf-8"))

    def evaluate(self, request):
        body = self.request_body(request)
        self.check_request(request, body)
        status, headers, raw = self.post(body)
        if status == 200:
            return json.loads(raw)  # Parse errors propagate as ambiguous: the call may be billed.
        self.raise_for_status(status, headers, raw)

    def close(self):
        if callable(getattr(self.http, "close", None)):
            self.http.close()


class BodySizeEnvelope:
    """Context validator from a documented request-body ceiling; never truncates.

    It makes no claim to count provider tokens: the server enforces its context limit and a
    rejection stops for review without shortening the input.
    """

    def __init__(self, model: str, max_request_bytes: int):
        if type(max_request_bytes) is not int or max_request_bytes < 1:
            raise ValueError("Declare a verified positive request-body ceiling")
        self.model, self.max_request_bytes = model, max_request_bytes

    def __call__(self, request):
        from decisionlift.features.questions.provider import api_preview

        wire = api_preview(request)
        if wire.get("model") != self.model:
            raise ValueError("Context envelope belongs to a different model")
        if len(canonical_json(wire).encode("utf-8")) > self.max_request_bytes:
            raise ValueError("Request exceeds the documented body-size ceiling; no truncation")


def extract(cache, client, limits, requests, *, validate_context, gate=None, phase="feature_creation",
            log=None, timings=None, campaign_available_usd=None, policy_revision_manifest=None):
    """Dispatch `requests` through the shared guarded extractor; returns its status counts."""
    from decisionlift.features.extraction.extraction import DatasetExtractor

    extractor = DatasetExtractor(cache, client, limits, gate=gate, validate_context=validate_context,
                                 phase=phase, log=log, timings=timings,
                                 campaign_available_usd=campaign_available_usd,
                                 policy_revision_manifest=policy_revision_manifest)
    return extractor, extractor.run(requests)
