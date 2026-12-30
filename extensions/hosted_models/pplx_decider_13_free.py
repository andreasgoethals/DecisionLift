"""Perplexity Decider 1.3 through OpenRouter's free, single-provider route."""

from ._openrouter import OpenRouterRoute, check_free

SPEC = OpenRouterRoute(
    "pplx_decider_13_free", "OpenRouter", "perplexity/pplx-decider-v1.3:free",
    "https://openrouter.ai/api/v1/decisions", "OPENROUTER_API_KEY",
    upstream="perplexity", upstream_label="Perplexity",
    max_input_rate=0, require_zdr=True, validate_usage=check_free,
)
HOSTED_BACKEND = SPEC.candidate()
