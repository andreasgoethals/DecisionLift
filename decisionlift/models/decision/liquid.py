"""LiquidAI/d1-3B (Liquid AI): open-weight decision model `liquid`."""

from decisionlift.models.decision._families import DecisionResources, Liquid

MODEL = Liquid(
    name="liquid",
    model="LiquidAI/d1-3B",
    revision="051bcc464b01b9f92942b364d9586b0ef5912432",
    provider="Liquid AI",
    order=1,
    resources=DecisionResources(),
)
