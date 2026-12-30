"""Gemini Decision 1 via a separately funded, single-provider OpenRouter release."""

from ._openrouter import GEMINI_RATE, OpenRouterRoute, check_google

SPEC = OpenRouterRoute(
    "gemini_decision_1_openrouter", "OpenRouter", "google/gemini-decision-1",
    "https://openrouter.ai/api/v1/decisions", "OPENROUTER_API_KEY",
    upstream="google-ai-studio", upstream_label="Google AI Studio",
    max_input_rate=GEMINI_RATE, require_zdr=False, validate_usage=check_google,
)
HOSTED_BACKEND = SPEC.candidate()
