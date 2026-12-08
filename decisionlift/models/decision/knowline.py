"""PelaAI/KnowLine-31B-Gen1 (Pela AI): open-weight decision model `knowline`."""

from decisionlift.models.decision._families import NEW_TORCH, Arena, DecisionResources

MODEL = Arena(
    name="knowline",
    model="PelaAI/KnowLine-31B-Gen1",
    revision="a45b64060e1d6928e7e20bdffd2c482e4ebf7de6",
    provider="Pela AI",
    order=15,
    resources=DecisionResources(cpus=14, torch=NEW_TORCH),
)
