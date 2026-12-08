"""A2 `field_order`: reverse the order of the named text fields; answers keep their order."""

from copy import deepcopy
from dataclasses import dataclass


@dataclass(frozen=True)
class FieldOrder:
    name: str = "field_order"
    #: The reviewed config/A/A2.yaml `transformation` this plug-in executes.
    transformation: str = "reverse_fields_only"

    def eligible(self, question, fields):
        return len(fields) >= 2

    def transform(self, payload):
        payload = deepcopy(payload)
        text = payload["state"]["text"]
        if len(text) < 2:
            raise ValueError("Field order requires two observed fields")
        payload["state"]["text"] = dict(reversed(list(text.items())))
        return payload

    def align(self, probabilities):
        return probabilities


INTERVENTION = FieldOrder()
