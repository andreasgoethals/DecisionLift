"""A2/meaning_swap as an ordinary intervention: reverse the meanings attached to the answers.

The study runner, sampler and export stay in `decisionlift.evaluations.A.meaning_swap`; this
plug-in exposes its transformation and alignment through the common intervention interface.
"""

from dataclasses import dataclass

ELIGIBLE_KINDS = ("binary_probability", "ordered_choice")


@dataclass(frozen=True)
class MeaningSwap:
    name: str = "meaning_swap"
    transformation: str = "reverse_answer_meanings"

    def eligible(self, question, fields):
        return question["kind"] in ELIGIBLE_KINDS

    def transform(self, payload):
        from decisionlift.evaluations.A.meaning_swap import swap

        return swap(payload)

    def align(self, probabilities):
        # Binary [P(other), P(positive)] and the nine regression levels both map back by reversal.
        return list(probabilities)[::-1]


INTERVENTION = MeaningSwap()
