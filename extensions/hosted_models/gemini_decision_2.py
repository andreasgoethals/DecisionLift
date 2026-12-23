"""Google gemini-decision-2. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "gemini_decision_2", "Google", "gemini-decision-2",
    "https://generativelanguage.googleapis.com/v1beta/decisions", "GEMINI_API_KEY",
    protocol="gemini", auth="x-goog-api-key",
)
HOSTED_BACKEND = SPEC.candidate()
