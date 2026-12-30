"""Liquid AI d1.3-ultra. Qualify this route against its own catalogue entry."""

from ._shared import Route

SPEC = Route(
    "liquid_d13_ultra", "Liquid AI", "d1.3-ultra",
    "https://api.liquid.ai/decisions/v1/systemone", "LIQUID_API_KEY",
    retryable_statuses=frozenset({429}),
)
HOSTED_BACKEND = SPEC.candidate()
