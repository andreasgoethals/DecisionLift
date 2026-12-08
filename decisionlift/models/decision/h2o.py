"""h2oai/h2o-lightning-4b (H2O.ai): open-weight decision model `h2o`."""

from decisionlift.models.decision._families import DecisionResources, Extended

MODEL = Extended(
    name="h2o",
    model="h2oai/h2o-lightning-4b",
    revision="e7b32490c9d2a994bd75a4d1ea7e45716080175e",
    provider="H2O.ai",
    order=6,
    resources=DecisionResources(),
    # The pinned checkpoint block; config/extractors.yaml keeps an identical copy for the
    # evaluation identity (tests/test_decision_model_hierarchy.py checks they agree).
    checkpoint_settings={
        "model": "h2oai/h2o-lightning-4b",
        "revision": "e7b32490c9d2a994bd75a4d1ea7e45716080175e",
        "delivery": "self_hosted",
        "context_tokens": 32000,
        "context_policy_note": "conservative_total_request_cap_also_bounds_publisher_32000_state_cap",
        "max_options": 255,
        "license": "Apache-2.0",
        "input_price_per_million_usd": None,
        "attention": "bidirectional_full_attention_causal_deltanet",
        "probability_policy": "publisher_temperature_and_noul_floor_0.801",
        "reference": "https://huggingface.co/h2oai/h2o-lightning-4b",
    },
)
