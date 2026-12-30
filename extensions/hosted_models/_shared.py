"""Opt-in hosted routes. A service name is never an immutable release by itself."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date
from uuid import NAMESPACE_URL, uuid5

from decisionlift.api import CredentialSpec, HostedBackend, HostedDecisionModel, Pricing, RateLimits
from decisionlift.core.utils.serialization import canonical_json, digest
from decisionlift.features.questions.provider import QUESTION_ID
from decisionlift.models.decision.hosted.client import BodySizeEnvelope, HostedClient

from . import _wire


def _offline(argv):
    if argv:
        raise ValueError("No hosted campaign is qualified for this candidate")
    return 0


def _unqualified(*args, **kwargs):
    raise ValueError("Select a reviewed release before opening or decoding this candidate")


@dataclass(frozen=True)
class Route:
    """One provider contract. Only a route's documented host can receive its own key."""

    name: str
    provider: str
    model: str
    endpoint: str
    env: str
    protocol: str = "systemone"
    auth: str = "Authorization"
    uses_deployment: bool = False
    disable_storage: bool = False
    deployment_path: str | None = None
    supports_request_only: bool = False
    indexed_legend: bool = False
    unbilled_pause_statuses: frozenset[int] = frozenset()
    retryable_statuses: frozenset[int] = frozenset()
    quota_decoder: Callable[[object], tuple[str, ...]] | None = None
    validate_usage: Callable[[object], None] | None = None
    observed_rounding: tuple[int, str] | None = None

    def validate_reviewed_route(self, raw):
        """Check any routing conditions independent of a reconciled price."""

    def body(self, request, model=None):
        body = _wire.body(self.protocol, model or self.deployment_path or self.model, json.loads(request.payload_json))
        if self.disable_storage:
            body["store"] = False
        return body

    def decode(self, payload, reply):
        return _wire.decode(self.protocol, payload, reply, self.name)

    def preview(self, request):
        return {"transport": "hosted_api", "model": self.model, "endpoint": self.endpoint,
                "body": self.body(request), "live_verified": False, "status": "needs_release_pin"}

    def candidate(self):
        # A preview cannot consume credits or be mistaken for an evaluated decision model.
        return HostedBackend(self.name + "_preview", _unqualified, _offline, preview=self.preview,
                             decode_response=_unqualified, request_body=self.body)

    def pin(self, release, checked_on, *, resource=None, deployment=None, reported_model=None,
            probability_decimals=None, precision_evidence=None, request_only=False):
        """Create a model for a reviewed release. No discovery, credentials or inference here."""
        if (not isinstance(release, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/@+-]*", release)
                or release.lower() in {"main", "latest", "default", "stable", "current", self.model.lower()}):
            raise ValueError("Specify a distinct provider release identifier")
        if type(request_only) is not bool or request_only and (
            not self.supports_request_only or reported_model is not None
        ):
            raise ValueError("Request-only identity requires a documented route without a reported model")
        if reported_model is not None and (not isinstance(reported_model, str) or not reported_model.strip()):
            raise ValueError("Invalid reported model")
        if probability_decimals is None and precision_evidence is None and self.observed_rounding:
            probability_decimals, precision_evidence = self.observed_rounding
        if probability_decimals is not None:
            if (type(probability_decimals) is not int or not 1 <= probability_decimals <= 12
                    or not isinstance(precision_evidence, str) or not precision_evidence.strip()):
                raise ValueError("Document the publisher's precision before allowing rounded probabilities")
        elif precision_evidence is not None:
            raise ValueError("Declare the documented probability precision")
        if not isinstance(checked_on, str) or date.fromisoformat(checked_on).isoformat() != checked_on:
            raise ValueError("Expected YYYY-MM-DD for the release check")
        endpoint = self.endpoint
        if "{resource}" in endpoint:
            if not isinstance(resource, str) or not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", resource):
                raise ValueError("Expected the provider's resource label only")
            endpoint = endpoint.format(resource=resource)
        elif resource is not None:
            raise ValueError("This provider has a fixed endpoint")
        if self.uses_deployment:
            if not isinstance(deployment, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", deployment):
                raise ValueError("Supply the Foundry deployment name")
        elif deployment is not None:
            raise ValueError("This route does not use a deployment name")
        target = deployment or self.deployment_path or self.model
        return Pinned(self, release, checked_on, endpoint, target, reported_model or self.model,
                      probability_decimals, precision_evidence, request_only)


class Pinned(HostedDecisionModel):
    """The release is externally documented. Reply identifiers are checked separately."""

    def __init__(self, spec, release, checked_on, endpoint, deployment, reported_model,
                 probability_decimals, precision_evidence, request_only):
        self.spec, self.name, self.provider = spec, spec.name, spec.provider
        self.model, self.revision = spec.model, release
        self.endpoint, self.deployment, self.reported_model = endpoint, deployment, reported_model
        self.checked_on = checked_on
        self.request_only = request_only
        self.probability_decimals = probability_decimals
        self.precision_evidence = precision_evidence
        self.pricing, self.rate_limits = Pricing(), RateLimits()
        self.credentials = CredentialSpec(spec.name, env_var=spec.env)
        # Reviewed release is already in settings.version. Evidence about an
        # unchanged request can improve without making the provider bill us twice.
        binding = digest([endpoint, deployment])
        mapping = "v2-no-store" if spec.disable_storage else "v1"
        if spec.protocol == "sqwish":
            mapping = "v2-no-fallback"
        elif spec.protocol == "openai":
            mapping = "v2-uncached"
        if request_only:
            # Never satisfy a strict request with a local, unconfirmed observation.
            mapping += "-request-only"
        self.backend = HostedBackend(
            self.name, self._client, _offline, credentials=self.credentials, preview=self._preview,
            decode_response=self._decode, request_body=self._body,
            api_mapping_version=f"{self.name}-{spec.protocol}-{mapping}-{binding}",
        )

    def body_limit(self, max_request_bytes):
        """Use the actual wire identity, including a named Foundry deployment."""
        return BodySizeEnvelope(self.deployment, max_request_bytes)

    def _check(self, settings):
        expected = dict(provider=self.name, model=self.model, version=self.revision,
                        api_mapping_version=self.api_mapping_version, request_configuration={})
        if any(settings.get(k) != v for k, v in expected.items()):
            raise ValueError("Request differs from the selected hosted release or route")

    def _preview(self, request):
        return {"transport": "hosted_api", "model": self.model, "version": self.revision,
                "release_checked_on": self.checked_on, "live_verified": False,
                "reported_model": None if self.request_only else self.reported_model,
                "probability_decimals": self.probability_decimals,
                "body": self.spec.body(request, self.deployment)}

    def _body(self, request):
        self._check(json.loads(request.settings_json))
        return self.spec.body(request, self.deployment)

    def _envelope(self, reply, *, check_usage=True):
        if check_usage and self.spec.validate_usage is not None and isinstance(reply, dict):
            self.spec.validate_usage(reply.get("usage"))
        if self.spec.protocol == "heygen":
            if (not isinstance(reply, dict) or set(reply) != {"data"}
                    or not isinstance(reply["data"], dict) or "error" in reply["data"]):
                raise ValueError("Invalid HeyGen decision envelope")
            return self._checked_projection(reply["data"])
        if self.spec.protocol == "gemini" and isinstance(reply, dict):
            usage = reply.get("usage")
            if isinstance(usage, dict):
                counts = dict(usage)
                for key in ("input_tokens", "output_tokens"):
                    alias = "total_" + key
                    if alias in counts:
                        if key in counts and (type(counts[key]) is not int or counts[key] != counts[alias]):
                            raise ValueError("Conflicting provider token counts")
                        counts[key] = counts[alias]
                reply = {**reply, "usage": counts}
        view = self._sage_envelope(reply)
        if self.name == "sage" or self.spec.protocol == "gemini":
            return self._checked_projection(view)
        return view

    @staticmethod
    def _checked_projection(view):
        """Keep malformed usage out of the ledger without losing the native answer."""
        usage = view.get("usage") if isinstance(view, dict) else None
        if usage is not None:
            if not isinstance(usage, dict) or "input_tokens" not in usage:
                raise ValueError("Invalid provider usage")
            for key in ("input_tokens", "output_tokens"):
                if key in usage and (type(usage[key]) is not int or usage[key] < 0):
                    raise ValueError("Invalid provider token count")
        return view

    def _sage_envelope(self, reply):
        """Keep the original metadata and expose the same fields to decoding and accounting."""
        if self.name != "sage" or not isinstance(reply, dict) or "meta" not in reply:
            return reply
        meta = reply["meta"]
        if not isinstance(meta, dict) or "error" in meta:
            raise ValueError("Invalid Sage response metadata")
        keys = ("model", "version", "usage")
        for key in keys:
            if key in meta and key in reply and canonical_json(reply[key]) != canonical_json(meta[key]):
                raise ValueError("Conflicting Sage response metadata")
        return {**reply, **{key: meta[key] for key in keys if key in meta}}

    def ledger_reply(self, raw):
        """Keep the original provider payload even when its billing fields conflict."""
        # The ledger expects a mapping with top-level model and usage. Save the
        # exact parsed response alongside these two projections when necessary.
        try:
            view = self._envelope(raw) if isinstance(raw, dict) else {}
            if isinstance(raw, dict) and self.name != "sage" and self.spec.protocol not in {"gemini", "heygen"}:
                return raw
        except (ValueError, TypeError):
            view = {}  # No trustworthy count. The ledger holds the reservation and stops.
        projected = {"provider_response": raw, "model": view.get("model"), "usage": view.get("usage")}
        if isinstance(view.get("version"), str):
            projected["version"] = view["version"]
        return projected

    def _without_usage(self, raw):
        """Ignore only usage in a private copy. Keep the provider's original envelope intact."""
        answer = dict(raw)
        if self.spec.protocol == "heygen":
            if isinstance(answer.get("data"), dict):
                answer["data"] = {k: v for k, v in answer["data"].items() if k != "usage"}
            return answer
        answer.pop("usage", None)
        if self.name == "sage" and isinstance(answer.get("meta"), dict):
            answer["meta"] = {k: v for k, v in answer["meta"].items() if k != "usage"}
        return answer

    def _decode(self, request, reply):
        settings = json.loads(request.settings_json)
        self._check(settings)
        reviewed = None
        try:
            if not isinstance(reply, dict) or "error" in reply:
                raise ValueError("Missing or failed decision")
            if "provider_response" in reply:
                reply = dict(reply)
                if "decisionlift_usage_review" in reply and not isinstance(reply["decisionlift_usage_review"], dict):
                    raise ValueError("Invalid reviewed usage envelope")
                reviewed = reply.pop("decisionlift_usage_review", None)
                raw = reply["provider_response"]
                expected = self.ledger_reply(raw)
                if "version" not in reply and "provider_response" in expected:
                    # Historical wrappers kept this field only inside the original response.
                    expected.pop("version", None)
                if not isinstance(raw, dict) or "error" in raw or expected != reply:
                    raise ValueError("Invalid saved provider response")
                if reviewed is not None:
                    if (set(reviewed) != {"request_key", "approval_sha256", "envelope_sha256"}
                            or reviewed.get("request_key") != request.cache_key
                            or reviewed.get("envelope_sha256") != digest(reply)
                            or not re.fullmatch(r"[a-f0-9]{64}", str(reviewed.get("approval_sha256")))
                            or reply.get("usage") is not None):
                        raise ValueError("Invalid reviewed usage envelope")
                    # The extractor verified the billing record. Remove only the conflicting
                    # usage projections from the decoder's private copy. Identity, versions,
                    # errors and the full answer still go through their normal checks.
                    self.spec.validate_reviewed_route(raw)
                    raw = self._without_usage(raw)
                reply = raw
            reply = self._envelope(reply, check_usage=reviewed is None)
            if self.request_only:
                # The reviewed schema has no identity field. Recheck a changed schema
                # before accepting either an unexpected ID or a newly versioned reply.
                if any(k in reply for k in ("model", "version", "modelVersion", "model_id", "model_version")):
                    raise ValueError("Unexpected identity in a request-only response")
            elif (reply.get("model") != self.reported_model
                  or reply.get("version", self.revision) != self.revision):
                raise ValueError("Missing or mismatched provider model or release")
            answer = self.spec.decode(json.loads(request.payload_json), reply)
            if not isinstance(answer, dict) or "error" in answer:
                raise ValueError("Invalid answer")
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("Malformed decision response") from exc
        return dict(provider=self.name, model=self.model, version=self.revision, settings_sha256=digest(settings),
                    answers={QUESTION_ID: answer}, usage=reply.get("usage"),
                    release_observed="version" in reply, checked_on=self.checked_on,
                    reported_model=reply.get("model"), precision_evidence=self.precision_evidence)

    def _client(self, settings, *, allow_network=False, http=None, dispatch_scope=None):
        self._check(settings)
        return Client(self, allow_network=allow_network, http=http, dispatch_scope=dispatch_scope)


class Receipt(dict):
    """The extractor logs this evidence separately from the native answer."""

    def __init__(self, model, raw):
        view = model.ledger_reply(raw)
        super().__init__(view)
        try:
            identity = model._envelope(raw) if isinstance(raw, dict) else {}
        except (ValueError, TypeError):
            # A usage conflict cannot erase an independent, observable identity.
            # The original projection still blocks dispatch pending a billing review.
            try:
                identity = model._envelope(model._without_usage(raw), check_usage=False)
            except (ValueError, TypeError):
                identity = {}  # Contradictory identity or malformed metadata is not evidence.
        observed = identity.get("version")
        reported = identity.get("model")
        self.release_evidence = {
            "checked_on": model.checked_on, "expected_version": model.revision,
            "reported_version": observed if isinstance(observed, str) else None,
            "reported_model": reported if isinstance(reported, str) else None,
            "probability_decimals": model.probability_decimals, "precision_evidence": model.precision_evidence,
        }


class Client(HostedClient):
    """Use DecisionLift's guarded extractor for dispatch. Never retry an ambiguous charge."""

    def __init__(self, model, *, allow_network, http, dispatch_scope):
        super().__init__(allow_network=allow_network, http=http)
        self.model = model
        self.provider_label, self.endpoint = model.provider, model.endpoint
        self.credentials = model.credentials
        self.unbilled_pause_statuses = model.spec.unbilled_pause_statuses
        self.retryable_statuses = model.spec.retryable_statuses
        if model.spec.protocol == "sqwish" and (not isinstance(dispatch_scope, str) or not dispatch_scope.strip()):
            raise ValueError("A persisted dispatch scope is required for Sqwish, distinct per replay")
        self.dispatch_scope = dispatch_scope
        self._dispatch = ContextVar("sqwish_dispatch")

    def headers(self):
        headers = super().headers()
        if self.model.spec.indexed_legend:
            # Nace's default is a list. Request index keys for exact scale validation.
            headers["X-Nace-Legend"] = "object"
        if self.model.spec.auth != "Authorization":
            headers[self.model.spec.auth] = headers.pop("Authorization").removeprefix("Bearer ")
        if self.model.spec.protocol == "sqwish":
            headers["Idempotency-Key"] = self._dispatch.get()
        return headers

    def quota_scopes(self, body):
        decode = self.model.spec.quota_decoder
        return decode(body) if decode is not None else super().quota_scopes(body)

    def request_body(self, request):
        return self.model.backend.request_body(request)

    def evaluate(self, request):
        if self.model.spec.protocol != "sqwish":
            return Receipt(self.model, super().evaluate(request))
        # One logical delivery can be recovered, while a separately scheduled
        # replay gets a distinct key. Never carry the current key between workers.
        identity = digest([self.endpoint, self.dispatch_scope, request.cache_key])
        token = self._dispatch.set(str(uuid5(NAMESPACE_URL, identity)))
        try:
            return Receipt(self.model, super().evaluate(request))
        finally:
            self._dispatch.reset(token)
