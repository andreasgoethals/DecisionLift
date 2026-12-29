"""Google gemini-decision-1. See README for the wire contract and qualification status."""

from ._gemini import quota_scopes
from ._shared import Route

SPEC = Route(
    "gemini_decision_1", "Google", "gemini-decision-1",
    "https://generativelanguage.googleapis.com/v1beta/decisions", "GEMINI_API_KEY",
    protocol="gemini", auth="x-goog-api-key", supports_request_only=True,
    # Google excludes HTTP 4xx responses from billing but still counts quota.
    unbilled_pause_statuses=frozenset({429}), quota_decoder=quota_scopes,
)
HOSTED_BACKEND = SPEC.candidate()
