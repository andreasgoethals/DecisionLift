"""OpenAI gpt-6-luna. See README for the wire contract and qualification status."""

from ._shared import Route


def _check_price_band(usage):
    """The reviewed tariff covers plain input only, with no paid cache writes."""
    if not isinstance(usage, dict):
        return  # The shared ledger already holds a reservation for missing counts.
    details = usage.get("input_tokens_details", {})
    if not isinstance(details, dict):
        raise ValueError("Invalid input token breakdown")
    for field in ("cached_tokens", "cache_write_tokens"):
        number = details.get(field, 0)
        if type(number) is not int or number != 0:
            raise ValueError("Resolve the cache tariff before accepting this usage")


SPEC = Route(
    "luna", "OpenAI", "gpt-6-luna",
    "https://api.openai.com/v1/decisions", "OPENAI_API_KEY",
    protocol="openai", validate_usage=_check_price_band,
)
HOSTED_BACKEND = SPEC.candidate()
