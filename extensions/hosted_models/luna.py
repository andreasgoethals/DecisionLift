"""OpenAI gpt-6-luna. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "luna", "OpenAI", "gpt-6-luna",
    "https://api.openai.com/v1/decisions", "OPENAI_API_KEY",
    protocol="openai",
)
HOSTED_BACKEND = SPEC.candidate()
