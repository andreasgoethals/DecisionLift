"""jaredpalmer/kev-27b (Jared Palmer): open-weight decision model `kev`."""

from decisionlift.models.decision._families import DecisionResources, Extended

MODEL = Extended(
    name="kev",
    model="jaredpalmer/kev-27b",
    revision="af0e6d551bdc2cc724f3e9d7a8bee1cd4fb8f7bf",
    provider="Jared Palmer",
    order=8,
    resources=DecisionResources(cpus=14),
    # The pinned checkpoint block; config/extractors.yaml keeps an identical copy for the
    # evaluation identity (tests/test_decision_model_hierarchy.py checks they agree).
    checkpoint_settings={
        "model": "jaredpalmer/kev-27b",
        "revision": "af0e6d551bdc2cc724f3e9d7a8bee1cd4fb8f7bf",
        "runtime_revision": "2074cc44256200bb37540103fa4572901faa10f3",
        "delivery": "self_hosted",
        "context_tokens": 65536,
        "context_policy_note": "conservative_total_request_cap_also_bounds_publisher_65536_state_cap",
        "max_options": 255,
        "license": "Apache-2.0",
        "input_price_per_million_usd": None,
        "reference": "https://github.com/jaredpalmer/kev",
    },
)
