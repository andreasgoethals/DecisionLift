"""nace-ai/drex-max-v1 (Nace AI): open-weight decision model `drex_max`."""

from decisionlift.models.decision._families import NEW_TORCH, DecisionResources, Frontier

MODEL = Frontier(
    name="drex_max",
    model="nace-ai/drex-max-v1",
    revision="005d4eb46cd2f2f56ae0e82c6444fba8363c9c17",
    provider="Nace AI",
    order=14,
    resources=DecisionResources(cpus=14, torch=NEW_TORCH),
)
