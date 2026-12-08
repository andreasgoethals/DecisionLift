"""vllm-sr/d3-turbo (vLLM Semantic Router): open-weight decision model `decision3`."""

from decisionlift.models.decision._families import DecisionResources, Extended

MODEL = Extended(
    name="decision3",
    model="vllm-sr/d3-turbo",
    revision="a0f3e9e59ebd1202fe1d4de1c4c0f9a986758cbb",
    provider="vLLM Semantic Router",
    order=9,
    resources=DecisionResources(cpus=14),
)
