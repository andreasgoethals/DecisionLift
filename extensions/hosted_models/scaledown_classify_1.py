"""ScaleDown classify-1. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "scaledown_classify_1", "ScaleDown", "classify-1",
    "https://api.scaledown.ai/v1/scaledown", "SCALEDOWN_API_KEY",
    protocol="scaledown", auth="x-api-key",
)
HOSTED_BACKEND = SPEC.candidate()
