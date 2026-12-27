"""Sqwish kettei-chub. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "kettei_chub", "Sqwish", "kettei-chub",
    "https://api.sqwish.ai/v1/decide", "SQWISH_API_KEY",
    protocol="sqwish",
)
HOSTED_BACKEND = SPEC.candidate()
