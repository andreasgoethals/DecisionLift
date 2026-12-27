"""HeyGen heygen-decision-1. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "heygen_decision_1", "HeyGen", "heygen-decision-1",
    "https://api.heygen.com/v3/models/decisions", "HEYGEN_API_KEY",
    protocol="heygen", auth="X-Api-Key",
)
HOSTED_BACKEND = SPEC.candidate()
