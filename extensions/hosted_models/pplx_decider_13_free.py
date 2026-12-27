"""Perplexity Decider 1.3 through OpenRouter's free, single-provider route."""

from . import _wire
from ._shared import Route


class FreeDecider(Route):
    """Keep the routed API distinct from Perplexity's direct deployment."""

    def body(self, request, model=None):
        if model is not None and model != self.model:
            raise ValueError("This route only supports the free Decider model")
        body = super().body(request)
        body["provider"] = {
            "only": ["perplexity"],
            "allow_fallbacks": False,
            "zdr": True,
            "data_collection": "deny",
            "max_price": {"prompt": 0, "completion": 0, "request": 0},
        }
        return body

    def decode(self, payload, reply):
        usage = reply.get("usage")
        if reply.get("provider") != "Perplexity" or not isinstance(usage, dict):
            raise ValueError("Missing or unexpected OpenRouter provider or usage")
        if (type(usage.get("cost")) not in (int, float) or usage["cost"] != 0
                or usage.get("is_byok", False) is not False):
            raise ValueError("Expected a verified zero-cost OpenRouter response")
        answer = super().decode(payload, reply)
        # OpenRouter defines score keys as the zero-based indices of the submitted
        # criteria. Supply the published mapping only when the echo is absent.
        if isinstance(answer, dict) and answer.get("type") == "score" and "legend" not in answer:
            question = _wire.question(payload)
            if question["type"] != "score":
                raise ValueError("Unexpected ordinal answer")
            answer = {**answer, "legend": _wire.legend(question)}
        return answer


SPEC = FreeDecider(
    "pplx_decider_13_free", "OpenRouter", "perplexity/pplx-decider-v1.3:free",
    "https://openrouter.ai/api/v1/decisions", "OPENROUTER_API_KEY",
)
HOSTED_BACKEND = SPEC.candidate()
