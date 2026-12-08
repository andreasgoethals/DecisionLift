"""Cloudflare/clef-flash (Cloudflare): open-weight decision model `cloudflare`."""

from decisionlift.models.decision._families import Clef, DecisionResources

MODEL = Clef(
    name="cloudflare",
    model="Cloudflare/clef-flash",
    revision="8b2e5fd17c09fd49bc2880b805d5323ec7ff4ff3",
    provider="Cloudflare",
    order=4,
    resources=DecisionResources(max_batch=8),
    # The pinned checkpoint block; config/extractors.yaml keeps an identical copy for the
    # evaluation identity (tests/test_decision_model_hierarchy.py checks they agree).
    checkpoint_settings={
        "model": "Cloudflare/clef-flash",
        "revision": "8b2e5fd17c09fd49bc2880b805d5323ec7ff4ff3",
        "delivery": "self_hosted",
        "license": "Apache-2.0",
        "context_tokens": 16384,
        "input_price_per_million_usd": None,
        "reference": "https://huggingface.co/Cloudflare/clef-flash",
    },
)
