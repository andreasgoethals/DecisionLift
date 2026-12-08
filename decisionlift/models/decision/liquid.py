"""LiquidAI/d1-3B (Liquid AI): open-weight decision model `liquid`."""

from decisionlift.models.decision._families import DecisionResources, Liquid

MODEL = Liquid(
    name="liquid",
    model="LiquidAI/d1-3B",
    revision="051bcc464b01b9f92942b364d9586b0ef5912432",
    provider="Liquid AI",
    order=1,
    resources=DecisionResources(),
    # The pinned checkpoint block; config/extractors.yaml keeps an identical copy for the
    # evaluation identity (tests/test_decision_model_hierarchy.py checks they agree).
    checkpoint_settings={
        "model": "LiquidAI/d1-3B",
        "revision": "051bcc464b01b9f92942b364d9586b0ef5912432",
        "delivery": "self_hosted",
        "context_tokens": 32768,
        "license": "LFM_Open_License",
        "input_price_per_million_usd": None,
        "reference": "https://huggingface.co/LiquidAI/d1-3B",
    },
)
