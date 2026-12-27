"""Levanto levanto-sage-2.1. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "sage", "Levanto", "levanto-sage-2.1",
    "https://api.levanto.ai/v1/systemone", "LEVANTO_API_KEY",
)
HOSTED_BACKEND = SPEC.candidate()
