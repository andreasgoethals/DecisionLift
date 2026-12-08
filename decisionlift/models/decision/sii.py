"""jylin001206/SII-Decision-27B-Full (SII): open-weight decision model `sii`."""

from decisionlift.models.decision._families import DecisionResources, Extended

MODEL = Extended(
    name="sii",
    model="jylin001206/SII-Decision-27B-Full",
    revision="8f5a51dcde7b0fd6a2eea3ab423bad5e3b11dfda",
    provider="SII",
    order=7,
    resources=DecisionResources(cpus=14),
    # The pinned checkpoint block; config/extractors.yaml keeps an identical copy for the
    # evaluation identity (tests/test_decision_model_hierarchy.py checks they agree).
    checkpoint_settings={
        "model": "jylin001206/SII-Decision-27B-Full",
        "revision": "8f5a51dcde7b0fd6a2eea3ab423bad5e3b11dfda",
        "runtime_revision": "1723d83cbda69f48641c273280b5a2d06d6b3510",
        "delivery": "self_hosted",
        "context_tokens": 6000,
        "max_options": 255,
        "license": "Apache-2.0",
        "input_price_per_million_usd": None,
        "reference": "https://github.com/amazingljy1206/SII-Decision",
    },
)
