"""vllm-sr/d3-turbo (vLLM Semantic Router): open-weight decision model `decision3`."""

from decisionlift.models.decision._families import DecisionResources, Extended

MODEL = Extended(
    name="decision3",
    model="vllm-sr/d3-turbo",
    revision="a0f3e9e59ebd1202fe1d4de1c4c0f9a986758cbb",
    provider="vLLM Semantic Router",
    order=9,
    resources=DecisionResources(cpus=14),
    # The pinned checkpoint block; config/extractors.yaml keeps an identical copy for the
    # evaluation identity (tests/test_decision_model_hierarchy.py checks they agree).
    checkpoint_settings={
        "model": "vllm-sr/d3-turbo",
        "revision": "a0f3e9e59ebd1202fe1d4de1c4c0f9a986758cbb",
        "delivery": "self_hosted",
        "context_tokens": 32768,
        "max_options": 255,
        "license": "Apache-2.0",
        "input_price_per_million_usd": None,
        "attention": "publisher_prefix_bidir",
        "reference": "https://huggingface.co/vllm-sr/d3-turbo",
    },
)
