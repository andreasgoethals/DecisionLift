"""One reviewed upstream per Decisions route, with no automatic fallback."""

from dataclasses import dataclass
from math import isclose

from . import _wire
from ._shared import Route


@dataclass(frozen=True, kw_only=True)
class OpenRouterRoute(Route):
    upstream: str
    upstream_label: str
    max_input_rate: float
    require_zdr: bool

    def body(self, request, model=None):
        if model is not None and model != self.model:
            raise ValueError("This route only supports its reviewed model")
        body = super().body(request)
        body["provider"] = {
            "only": [self.upstream],
            "allow_fallbacks": False,
            "data_collection": "deny",
            "max_price": {"prompt": self.max_input_rate, "completion": 0, "request": 0},
        }
        if self.require_zdr:
            body["provider"]["zdr"] = True
        return body

    def validate_reviewed_route(self, raw):
        # A reviewed cost cannot turn a bring-your-own-key route into the pinned deployment.
        usage = raw.get("usage")
        if isinstance(usage, dict) and usage.get("is_byok", False) is not False:
            raise ValueError("Unexpected OpenRouter billing route")

    def decode(self, payload, reply):
        if reply.get("provider") != self.upstream_label:
            raise ValueError("Missing or unexpected OpenRouter provider")
        answer = super().decode(payload, reply)
        # Score keys are zero-based indices of the submitted criteria. Only
        # supply the documented mapping when there is no provider echo.
        if isinstance(answer, dict) and answer.get("type") == "score" and "legend" not in answer:
            question = _wire.question(payload)
            if question["type"] != "score":
                raise ValueError("Unexpected ordinal answer")
            answer = {**answer, "legend": _wire.legend(question)}
        return answer


def check_free(usage):
    if (not isinstance(usage, dict) or type(usage.get("cost")) not in (int, float)
            or usage["cost"] != 0 or usage.get("is_byok", False) is not False):
        raise ValueError("Expected a verified zero-cost OpenRouter response")


GEMINI_RATE = 0.10  # USD per million input tokens. No output fees.


def check_google(usage):
    """Reject missing charges, BYOK, discounts and any other tariff before settling spend."""
    if (not isinstance(usage, dict) or usage.get("is_byok") is not False
            or type(usage.get("input_tokens")) is not int or not 1 <= usage["input_tokens"] <= 262144
            or type(usage.get("output_tokens")) is not int or usage["output_tokens"] < 0
            or type(usage.get("cost")) not in (int, float)
            or not isclose(usage["cost"], usage["input_tokens"] * GEMINI_RATE / 1e6,
                           rel_tol=1e-12, abs_tol=1e-12)):
        raise ValueError("Check the OpenRouter input tariff and account charge")
