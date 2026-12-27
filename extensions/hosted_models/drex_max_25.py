"""Nace drex-max-v2.5. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "drex_max_25", "Nace", "drex-max-v2.5",
    "https://console.nace.ai/v1/systemone", "NACE_API_KEY",
    indexed_legend=True, unbilled_pause_statuses=frozenset({429}),
)
HOSTED_BACKEND = SPEC.candidate()
