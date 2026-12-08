"""bespokelabs/Bespoke-Nimble-9B (Bespoke Labs): open-weight decision model `nimble`."""

from decisionlift.models.decision._families import DecisionResources, Extended

MODEL = Extended(
    name="nimble",
    model="bespokelabs/Bespoke-Nimble-9B",
    revision="bd792f44ec8e265be861bfcdf4e05967ffe0e858",
    provider="Bespoke Labs",
    order=10,
    resources=DecisionResources(),
    # The pinned checkpoint block; config/extractors.yaml keeps an identical copy for the
    # evaluation identity (tests/test_decision_model_hierarchy.py checks they agree).
    checkpoint_settings={
        "model": "bespokelabs/Bespoke-Nimble-9B",
        "revision": "bd792f44ec8e265be861bfcdf4e05967ffe0e858",
        "base_model": "Qwen/Qwen3.5-9B",
        "base_model_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "delivery": "self_hosted",
        "context_tokens": 8192,
        "max_options": 255,
        "license": "Apache-2.0",
        "calibration_temperature": 1.0,
        "input_price_per_million_usd": None,
        "reference": "https://huggingface.co/bespokelabs/Bespoke-Nimble-9B",
    },
)
