"""sthanika-ai/Sieve-31B-v3 (Sthanika AI): open-weight decision model `sieve`."""

from decisionlift.models.decision._families import NEW_TORCH, Arena, DecisionResources

MODEL = Arena(
    name="sieve",
    model="sthanika-ai/Sieve-31B-v3",
    revision="ed0a046788205f0457918af8dbae3c6e8c3ee9f5",
    provider="Sthanika AI",
    order=16,
    resources=DecisionResources(cpus=14, torch=NEW_TORCH),
    # The pinned checkpoint block; config/extractors.yaml keeps an identical copy for the
    # evaluation identity (tests/test_decision_model_hierarchy.py checks they agree).
    checkpoint_settings={
        "model": "sthanika-ai/Sieve-31B-v3",
        "revision": "ed0a046788205f0457918af8dbae3c6e8c3ee9f5",
        "delivery": "self_hosted",
        "context_tokens": 32768,
        "max_options": 255,
        "input_modalities": ["text"],
        "license": "Apache-2.0",
        "input_price_per_million_usd": None,
        "reference": "https://huggingface.co/sthanika-ai/Sieve-31B-v3",
    },
)
