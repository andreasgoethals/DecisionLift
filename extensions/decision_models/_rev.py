"""Rev scores one complete path per criterion. Count the same tokenizer calls it executes."""

from __future__ import annotations

from contextvars import ContextVar

from decisionlift.features.questions.provider import QUESTION_ID, probability_distribution

from ._shared import Candidate, Prepared, module


def _plan(api, tokenizer, request):
    question = request["questions"][QUESTION_ID]
    paths = api.render_paths(request["state"], question)
    return Prepared.from_ids(*(tokenizer.encode(path, add_special_tokens=False).ids for path in paths))


def _answer(question, reply):
    if not isinstance(reply, dict) or reply.get("type") != question["type"]:
        raise ValueError("Rev replied to the wrong task")
    if question["type"] == "noul":
        return {"type": "noul", "noul": reply["noul"]}
    probs = reply.get("probabilities")
    if not isinstance(probs, dict) or not probs:
        raise ValueError("Invalid Rev distribution")
    probability_distribution(list(probs.values()), "rev")
    # Rev reports probabilities, with no separate confidence estimate. Preserve
    # the distribution and mark the maximum as a derived confidence in settings.
    if question["type"] == "choice":
        return {"type": "choice", "choice": reply["answer"], "probabilities": probs,
                "confidence": max(probs.values())}
    if any(type(i) is not int for i in probs) or set(probs) != set(range(len(question["criteria"]))):
        raise ValueError("Invalid Rev score indices")
    return {"type": "score", "score": reply["score"], "confidence": max(probs.values()),
            "probabilities": {str(i): p for i, p in probs.items()},
            "legend": {str(i): v for i, v in enumerate(question["criteria"])}}


def _unclipped(tokenizer):
    if tokenizer.truncation is not None or tokenizer.padding is not None:
        raise ValueError("Rev requires unpadded paths without truncation")
    return tokenizer


class _CountingTokenizer:
    """Observe the publisher's actual encode calls without a second tokenization pass."""

    def __init__(self, tokenizer):
        self.native = _unclipped(tokenizer)
        self.count = ContextVar("rev_input_tokens")

    def encode(self, *args, **kwargs):
        result = self.native.encode(*args, **kwargs)
        self.count.set(self.count.get() + len(result.ids))
        return result


class Rev(Candidate):
    def _api(self, folder):
        return module(folder, "_decisionlift_" + self.name, "rev_score")

    def encoder(self, folder):
        from tokenizers import Tokenizer

        api = self._api(folder)
        tok = _unclipped(Tokenizer.from_file(str(folder / "tokenizer.json")))
        return lambda request: _plan(api, tok, request)

    def runtime(self, weights, folder, torch):
        api = self._api(folder)
        scorer = api.RevScorer(weights, device="cuda:0")
        scorer.tokenizer = counted = _CountingTokenizer(scorer.tokenizer)

        def predict(request):
            q = request["questions"][QUESTION_ID]
            token = counted.count.set(0)
            try:
                answer = _answer(q, scorer.decide(request["state"], q))
                usage = {"input_tokens": counted.count.get(), "output_tokens": 0}
            finally:
                counted.count.reset(token)
            return {"answers": {QUESTION_ID: answer}, "usage": usage}

        return predict
