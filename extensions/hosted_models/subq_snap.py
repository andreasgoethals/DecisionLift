"""SubQ subq-snap-1.3. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "subq_snap", "SubQ", "subq-snap-1.3",
    "https://api.subq.ai/v1/systemone", "SUBQ_API_KEY", disable_storage=True,
)
HOSTED_BACKEND = SPEC.candidate()
