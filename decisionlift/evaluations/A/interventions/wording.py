"""A2 `wording`: replace the question sentence by one of its reviewed paraphrases.

The paraphrases are reviewed data (config/A2_question_versions.csv), not generated text;
`transform(payload, text=...)` installs the reviewed sentence the variant selects.
"""

from copy import deepcopy
from dataclasses import dataclass


@dataclass(frozen=True)
class Wording:
    name: str = "wording"
    #: Reviewed alternatives instead of a transformation (config/A/A2.yaml `reviewed_alternatives`).
    transformation: None = None
    variant_prefix: str = "paraphrase_"

    def eligible(self, question, fields):
        return True

    def transform(self, payload, *, text):
        payload = deepcopy(payload)
        payload["question"]["text"] = text
        return payload

    def align(self, probabilities):
        return probabilities


INTERVENTION = Wording()
