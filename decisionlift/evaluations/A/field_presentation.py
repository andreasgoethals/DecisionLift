"""A2 field-order intervention at the publisher's text/token interface.

Each decision model declares its own ordered-state interface (`DecisionModel.present_fields`
and `present_fields_in_batch`); the renderers live with the runtimes in
`decisionlift.models.decision.runtimes.presentation`. This module keeps the shared checks.
"""

import json

from decisionlift.core import registry
from decisionlift.core.interfaces import DecisionModel
from decisionlift.core.utils.serialization import digest
from decisionlift.features.questions.provider import response_features, semantic_question
from decisionlift.features.questions.requests import require_nonempty_text
from decisionlift.models.decision.runtimes.presentation import Presentation
from decisionlift.models.decision.runtimes.registry import ADDED

__all__ = ["ADDED", "Presentation", "evaluate_in_batch", "prepare"]


def _model(provider):
    model = registry.discover("decision").get(provider)
    if model is None:
        raise ValueError(f"No explicit ordered-state interface for {provider}")
    return model


def _batches(model) -> bool:
    return type(model).present_fields_in_batch is not DecisionModel.present_fields_in_batch


def __getattr__(name):
    if name == "PROVIDERS":
        # Decision models that declare a native ordered-state interface.
        return {n for n, m in registry.discover("decision").items() if m.presents_fields}
    raise AttributeError(name)


def evaluate_in_batch(client, requests, position, presentation):
    """Use the same ordered state that produced the witness, at its historical padding position."""
    model = registry.discover("decision").get(client.provider)
    if model is None or not _batches(model) or presentation.batch_row is None:
        raise ValueError("Publisher has no verified ordered-field batch interface")
    if not 1 <= len(requests) <= client.settings["request_configuration"]["batch_size"]:
        raise ValueError("Ordered-field replay exceeds the pinned batch size")
    if any(json.loads(r.settings_json) != client.settings for r in requests):
        raise ValueError("Ordered-field batch differs from the loaded runtime")
    if len(requests) == 1:
        result = presentation.evaluate(client)
        response_features(requests[position], result)
        return result
    payloads = [json.loads(r.payload_json) for r in requests]
    questions = [semantic_question(p["question"]) for p in payloads]
    counts = [presentation.input_tokens if i == position else client.counter(p) for i, p in enumerate(payloads)]
    if any(n > client.counter.limit for n in counts):
        raise ValueError("Ordered-field batch exceeds the native context limit")
    with client.torch.inference_mode():
        raw = model.present_fields_in_batch(client, payloads, questions, counts, position, presentation)
    client.torch.cuda.synchronize()
    responses = []
    for item, req, count in zip(raw, requests, counts, strict=True):
        if item["usage"]["input_tokens"] != count:
            raise ValueError("Ordered-field batch token count differs from the native input")
        response = dict(provider=client.provider, model=client.settings["model"], version=client.settings["version"],
                        settings_sha256=digest(client.settings), answers=item["answers"], usage=item["usage"],
                        publisher_response=item)
        response_features(req, response)
        responses.append(response)
    return responses[position]


def prepare(client, payload):
    """Use one ordered state for the native-token witness and its actual forward pass."""
    require_nonempty_text(payload)
    return _model(client.provider).present_fields(client, payload)
