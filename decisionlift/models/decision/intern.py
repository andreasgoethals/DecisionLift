"""internlm/Intern-Decision-4B (Shanghai AI Laboratory (InternLM)): open-weight decision model `intern`."""

from decisionlift.models.decision._families import DecisionResources, InternEngine

MODEL = InternEngine(
    name="intern",
    model="internlm/Intern-Decision-4B",
    revision="0e5e6aa7d6d750e2b1504ba11a8136cb58aeb3cd",
    provider="Shanghai AI Laboratory (InternLM)",
    order=5,
    resources=DecisionResources(),
    # The pinned checkpoint block; config/extractors.yaml keeps an identical copy for the
    # evaluation identity (tests/test_decision_model_hierarchy.py checks they agree).
    checkpoint_settings={
        "model": "internlm/Intern-Decision-4B",
        "revision": "0e5e6aa7d6d750e2b1504ba11a8136cb58aeb3cd",
        "delivery": "self_hosted",
        "license": "Apache-2.0",
        "context_tokens": 8192,
        "max_options": 62,
        "calibration_temperature": 1.99241824,
        "input_price_per_million_usd": None,
        "reference": "https://huggingface.co/internlm/Intern-Decision-4B",
    },
)
