"""Inception mercury-decide. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "mercury_decide", "Inception", "mercury-decide",
    "https://api.inceptionlabs.ai/v1/decisions", "INCEPTION_API_KEY",
)
HOSTED_BACKEND = SPEC.candidate()
