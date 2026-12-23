"""TypeSafe jev-1.16.0. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "jev_116", "TypeSafe", "jev-1.16.0",
    "https://api.typesafe.ai/v1/systemone", "TYPESAFE_API_KEY",
)
HOSTED_BACKEND = SPEC.candidate()
