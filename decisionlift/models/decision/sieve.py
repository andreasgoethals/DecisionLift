"""sthanika-ai/Sieve-31B-v3 (Sthanika AI): open-weight decision model `sieve`."""

from decisionlift.models.decision._families import NEW_TORCH, Arena, DecisionResources

MODEL = Arena(
    name="sieve",
    model="sthanika-ai/Sieve-31B-v3",
    revision="ed0a046788205f0457918af8dbae3c6e8c3ee9f5",
    provider="Sthanika AI",
    order=16,
    resources=DecisionResources(cpus=14, torch=NEW_TORCH),
)
