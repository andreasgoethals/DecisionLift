"""Sciforium Sciforium/Solon-1.0. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "solon", "Sciforium", "Sciforium/Solon-1.0",
    "https://api.sciforium.com/v1/systemone", "SCIFORIUM_API_KEY",
)
HOSTED_BACKEND = SPEC.candidate()
