"""Celeris celeris-1.1-decision. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "celeris_11", "Celeris", "celeris-1.1-decision",
    "https://inference.celeris.ai/celeris-1-decision/v1/systemone", "CELERIS_API_KEY",
    retryable_statuses=frozenset({429}),
)
HOSTED_BACKEND = SPEC.candidate()
