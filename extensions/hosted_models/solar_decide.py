"""Upstage solar-decide. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "solar_decide", "Upstage", "solar-decide",
    "https://api.upstage.ai/v1/systemone", "UPSTAGE_API_KEY",
)
HOSTED_BACKEND = SPEC.candidate()
