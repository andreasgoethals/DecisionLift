"""Offline adapter previews. No credentials, network or model loading.

These match the implemented transports without loading them. Actual provider/GPU
compatibility still requires an approved pilot and context checks. Each decision model
declares its own call shape (`DecisionModel.preview`); hosted models delegate to their backend.
"""

from __future__ import annotations

import json

from decisionlift.features.questions.requests import require_nonempty_text

PERPLEXITY_SOURCE = (
    "https://huggingface.co/perplexity-ai/pplx-decider-v1.1-27b/blob/"
    "14c9d90137962d300f3de95633f7b6535e80c5ce/source/src/autojev/model.py"
)


def preview(request, provider):
    """Return documentation-verified call shapes, never execute their transports.

    Offline placeholders name an already staged, reviewed checkpoint; constructing
    a preview never imports a publisher runtime or downloads a checkpoint.
    """
    require_nonempty_text(json.loads(request.payload_json))
    from decisionlift.core.registry import discover

    backend = discover("hosted").get(provider)
    if callable(offline := getattr(backend, "preview", None)):
        return offline(request)
    model = discover("decision").get(provider)
    if model is None:
        raise ValueError("Unknown extractor")
    return model.preview(request)
