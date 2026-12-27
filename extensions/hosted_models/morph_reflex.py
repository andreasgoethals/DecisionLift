"""Morph reflex. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "morph_reflex", "Morph", "reflex",
    "https://api.morphllm.com/v1/systemone", "MORPH_API_KEY",
)
HOSTED_BACKEND = SPEC.candidate()
