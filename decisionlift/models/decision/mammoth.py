"""baselabs/mammoth-1 (Base Labs): open-weight decision model `mammoth`."""

from decisionlift.models.decision._families import NEW_TORCH, DecisionResources, Frontier

MODEL = Frontier(
    name="mammoth",
    probability_decimals=6,  # Publisher qev.answers rounds probabilities to six decimals.
    model="baselabs/mammoth-1",
    revision="61cec44c281c693992e3d6ebeb44dd3402dfa186",
    provider="Base Labs",
    probability_policy="mammoth-six-decimal-simplex-v1",
    order=13,
    resources=DecisionResources(cpus=14, torch=NEW_TORCH),
    # The pinned checkpoint block; config/extractors.yaml keeps an identical copy for the
    # evaluation identity (tests/test_decision_model_hierarchy.py checks they agree).
    checkpoint_settings={
        "model": "baselabs/mammoth-1",
        "revision": "61cec44c281c693992e3d6ebeb44dd3402dfa186",
        "delivery": "self_hosted",
        "context_tokens": 16384,
        "max_options": 255,
        "input_modalities": ["text"],
        "license": "MIT",
        "input_price_per_million_usd": None,
        "reference": "https://huggingface.co/baselabs/mammoth-1",
    },
)
