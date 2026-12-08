"""LiquidAI/d1-2B (Liquid AI): open-weight decision model `liquid_lfm3`."""

from decisionlift.models.decision._families import DecisionResources, LiquidMean

MODEL = LiquidMean(
    name="liquid_lfm3",
    model="LiquidAI/d1-2B",
    revision="cfe5760ff5d5998f91d9ac56bd4b2dbd96996d41",
    provider="Liquid AI",
    order=11,
    resources=DecisionResources(),
    # The pinned checkpoint block; config/extractors.yaml keeps an identical copy for the
    # evaluation identity (tests/test_decision_model_hierarchy.py checks they agree).
    checkpoint_settings={
        "model": "LiquidAI/d1-2B",
        "revision": "cfe5760ff5d5998f91d9ac56bd4b2dbd96996d41",
        "delivery": "self_hosted",
        "context_tokens": 128000,
        "license": "LFM_Open_License_v1.0",
        "input_price_per_million_usd": None,
        "score_readout": "mean",
        "input_modalities": ["text"],
        "reference": "https://huggingface.co/LiquidAI/d1-2B",
    },
)
