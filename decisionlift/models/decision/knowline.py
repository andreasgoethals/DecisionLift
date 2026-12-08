"""PelaAI/KnowLine-31B-Gen1 (Pela AI): open-weight decision model `knowline`."""

from decisionlift.models.decision._families import NEW_TORCH, Arena, DecisionResources

MODEL = Arena(
    name="knowline",
    model="PelaAI/KnowLine-31B-Gen1",
    revision="a45b64060e1d6928e7e20bdffd2c482e4ebf7de6",
    provider="Pela AI",
    order=15,
    engine_render=True,  # The publisher engine renders one prompt per question.
    resources=DecisionResources(cpus=14, torch=NEW_TORCH),
    # The pinned checkpoint block; config/extractors.yaml keeps an identical copy for the
    # evaluation identity (tests/test_decision_model_hierarchy.py checks they agree).
    checkpoint_settings={
        "model": "PelaAI/KnowLine-31B-Gen1",
        "revision": "a45b64060e1d6928e7e20bdffd2c482e4ebf7de6",
        "delivery": "self_hosted",
        "context_tokens": 32768,
        "max_options": 255,
        "input_modalities": ["text"],
        "license": "Apache-2.0",
        "input_price_per_million_usd": None,
        "reference": "https://huggingface.co/PelaAI/KnowLine-31B-Gen1",
    },
)
