"""perplexity-ai/pplx-decider-v1.1-27b (Perplexity): open-weight decision model `perplexity`."""

from decisionlift.models.decision._families import NEW_TORCH, DecisionResources, Perplexity

MODEL = Perplexity(
    name="perplexity",
    model="perplexity-ai/pplx-decider-v1.1-27b",
    revision="14c9d90137962d300f3de95633f7b6535e80c5ce",
    provider="Perplexity",
    order=3,
    resources=DecisionResources(cpus=14, torch=NEW_TORCH, max_batch=8),
    # The pinned checkpoint block; config/extractors.yaml keeps an identical copy for the
    # evaluation identity (tests/test_decision_model_hierarchy.py checks they agree).
    checkpoint_settings={
        "model": "perplexity-ai/pplx-decider-v1.1-27b",
        "revision": "14c9d90137962d300f3de95633f7b6535e80c5ce",
        "delivery": "self_hosted",
        "context_tokens": 8192,
        "license": "Apache-2.0",
        "input_price_per_million_usd": None,
        "reference": "https://huggingface.co/perplexity-ai/pplx-decider-v1.1-27b",
    },
)
