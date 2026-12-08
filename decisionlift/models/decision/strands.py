"""StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 (Strands Agents): open-weight decision model `strands`."""

from decisionlift.models.decision._families import DecisionResources, Strands

MODEL = Strands(
    name="strands",
    probability_decimals=4,  # Publisher infer._to_answer rounds probabilities to four decimals.
    model="StrandsAgents/strands-decider-2B-qwen3.5-v1-2610",
    revision="216d1ccb46a9e9b036eb9187b248db98480f77d4",
    provider="Strands Agents",
    probability_policy="strands-four-decimal-simplex-v1",
    score_policy="strands-four-decimal-envelope-v1",
    order=2,
    resources=DecisionResources(),
    # The pinned checkpoint block; config/extractors.yaml keeps an identical copy for the
    # evaluation identity (tests/test_decision_model_hierarchy.py checks they agree).
    checkpoint_settings={
        "model": "StrandsAgents/strands-decider-2B-qwen3.5-v1-2610",
        "revision": "216d1ccb46a9e9b036eb9187b248db98480f77d4",
        "base_model": "Qwen/Qwen3.5-2B-Base",
        "base_model_revision": "b1485b2fa6dfa1287294f269f5fb618e03d52d7c",
        "base_revision_source": "checkpoint_provenance_json",
        "base_revision_caveat": "publisher_inferred_training_time_revision_not_originally_pinned",
        "runtime_revision": "b9fc83626bcca822d00f822d6c2e151b8d244ee9",
        "strict_window_required": True,
        "serialize_calls_per_engine": True,
        "delivery": "self_hosted",
        "license": "Apache-2.0",
        "input_price_per_million_usd": None,
        "reference": "https://github.com/strands-labs/strands-decider",
        "context_tokens": 4096,
    },
)
