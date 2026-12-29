"""Keep field order for a Starlord intervention without changing its frozen renderer."""

import json
import sys
from functools import partial
from pathlib import Path

from decisionlift.core.utils.serialization import digest
from decisionlift.models.decision.runtimes.presentation import Presentation

from .._shared import request_for


class _FieldName(str):
    """The pinned codec sorts JSON keys. Change only how text field names compare."""

    def __new__(cls, name, position):
        key = super().__new__(cls, name)
        key.position = position
        return key

    def __lt__(self, other):
        if not isinstance(other, _FieldName):
            return NotImplemented
        return self.position < other.position


class StarlordFields:
    name = "starlord_27b"
    model = "xsdfasfgsa/Starlord-27B-v2.4"
    revision = "c4829ff3d1ef22447505613e2a508c215a9d41e9"

    def present_fields(self, client, payload):
        counter = client.counter
        codec = sys.modules.get("dynamic_candidate_codec")
        source = counter.folder / "inference/vendor/dynamic_candidate_codec.py"
        if (counter.provider != self.name or client.provider != self.name or codec is None
                or Path(codec.__file__).resolve() != source.resolve()):
            raise ValueError("Expected the pinned Starlord renderer")
        request = request_for(payload)
        state = request["state"]
        text = state["text"]
        if not isinstance(text, dict) or len(text) < 2 or any(type(key) is not str for key in text):
            raise ValueError("Starlord field order needs at least two named fields")
        # No global patch. All fields retain the same names, values, escaping and separators.
        ordered = {_FieldName(k, i): v for i, (k, v) in enumerate(text.items())}
        request["state"] = {**state, "text": ordered}
        expected = json.dumps(state, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        if codec._stable_json(request["state"]) != expected:
            raise ValueError("Starlord changed more than text field order")
        plan = counter.plan(request)
        return Presentation(digest(plan.sequences), plan.count, partial(client.model, request))


FIELD_PRESENTER = StarlordFields()
