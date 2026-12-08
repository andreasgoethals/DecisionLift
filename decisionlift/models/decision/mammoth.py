"""baselabs/mammoth-1 (Base Labs): open-weight decision model `mammoth`."""

from decisionlift.models.decision._families import NEW_TORCH, DecisionResources, Frontier

MODEL = Frontier(
    name="mammoth",
    probability_decimals=6,  # Publisher qev.answers rounds probabilities to six decimals.
    model="baselabs/mammoth-1",
    revision="61cec44c281c693992e3d6ebeb44dd3402dfa186",
    provider="Base Labs",
    probability_policy="mammoth-six-decimal-simplex-v1",
    order=13,
    resources=DecisionResources(cpus=14, torch=NEW_TORCH),
)
