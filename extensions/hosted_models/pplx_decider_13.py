"""Perplexity pplx-decider-v1.3. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "pplx_decider_13", "Perplexity", "pplx-decider-v1.3",
    "https://api.perplexity.ai/v1/decisions", "PERPLEXITY_API_KEY",
    protocol="text_state",
)
HOSTED_BACKEND = SPEC.candidate()
