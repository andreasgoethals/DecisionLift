"""fastino/GLiDE-27B (Fastino): open-weight decision model `glide`."""

from decisionlift.models.decision._families import NEW_TORCH, DecisionResources, Glide

MODEL = Glide(
    name="glide",
    model="fastino/GLiDE-27B",
    revision="4d32743ae96b74f0116f050d37742bbd43c04e7d",
    provider="Fastino",
    order=12,
    resources=DecisionResources(cpus=14, torch=NEW_TORCH, max_batch=8),
    # The pinned checkpoint block; config/extractors.yaml keeps an identical copy for the
    # evaluation identity (tests/test_decision_model_hierarchy.py checks they agree).
    checkpoint_settings={
        "model": "fastino/GLiDE-27B",
        "revision": "4d32743ae96b74f0116f050d37742bbd43c04e7d",
        "delivery": "self_hosted",
        "context_tokens": 39992,
        "publisher_context_tokens": 40000,
        "reserved_context_positions": 8,
        "max_options": 255,
        "batch_token_budget": 16384,
        "input_modalities": ["text"],
        "license": "Fastino-Community-License",
        "license_note": "research_and_benchmarking_excluded_from_production_commercial_restrictions",
        "input_price_per_million_usd": None,
        "attention": "noncausal_full_attention_native_linear_recurrence",
        "recurrent_depth": "publisher_midloop_two_passes_blocks_24_35_and_36_47",
        "probability_policy": "native_temperature_1.0_no_rescaling",
        "score_readout": "mean_from_native_probabilities_preserve_native_modal_score",
        "reference": "https://huggingface.co/fastino/GLiDE-27B",
    },
)
