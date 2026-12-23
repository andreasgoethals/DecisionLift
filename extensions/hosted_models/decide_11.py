"""Cadentic decide-1.1. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "decide_11", "Cadentic", "decide-1.1",
    "https://api.decide.sh/v1/decide", "DECIDE_API_KEY",
)
HOSTED_BACKEND = SPEC.candidate()
