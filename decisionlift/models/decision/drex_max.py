"""nace-ai/drex-max-v1 (Nace AI): open-weight decision model `drex_max`."""

from decisionlift.models.decision._families import NEW_TORCH, DecisionResources, Frontier

MODEL = Frontier(
    name="drex_max",
    model="nace-ai/drex-max-v1",
    revision="005d4eb46cd2f2f56ae0e82c6444fba8363c9c17",
    provider="Nace AI",
    order=14,
    resources=DecisionResources(cpus=14, torch=NEW_TORCH),
    # The pinned checkpoint block; config/extractors.yaml keeps an identical copy for the
    # evaluation identity (tests/test_decision_model_hierarchy.py checks they agree).
    checkpoint_settings={
        "model": "nace-ai/drex-max-v1",
        "revision": "005d4eb46cd2f2f56ae0e82c6444fba8363c9c17",
        "delivery": "self_hosted",
        "context_tokens": 16384,
        "max_options": 255,
        "input_modalities": ["text"],
        "license": "Nace.AI Open RAIL-M",
        "input_price_per_million_usd": None,
        "reference": "https://huggingface.co/nace-ai/drex-max-v1",
    },
)
