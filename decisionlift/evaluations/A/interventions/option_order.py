"""A2 `option_order`: reverse a multiclass question's answers; align outputs by class identity."""

from copy import deepcopy
from dataclasses import dataclass


@dataclass(frozen=True)
class OptionOrder:
    name: str = "option_order"
    transformation: str = "reverse_options_only"

    def eligible(self, question, fields):
        return question["kind"] == "choice"

    def transform(self, payload):
        payload = deepcopy(payload)
        q = payload["question"]
        if q["kind"] != "choice":
            raise ValueError("Option order requires multiclass")
        q["allowed_answers"].reverse()
        if "answer_descriptions" in q:
            q["answer_descriptions"].reverse()
        return payload

    def align(self, probabilities):
        # A reversed copy: the caller's sequence (list, tuple or array) is never mutated.
        return list(probabilities)[::-1]


INTERVENTION = OptionOrder()
