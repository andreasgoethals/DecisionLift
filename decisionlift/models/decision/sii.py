"""jylin001206/SII-Decision-27B-Full (SII): open-weight decision model `sii`."""

from decisionlift.models.decision._families import DecisionResources, Extended

MODEL = Extended(
    name="sii",
    model="jylin001206/SII-Decision-27B-Full",
    revision="8f5a51dcde7b0fd6a2eea3ab423bad5e3b11dfda",
    provider="SII",
    order=7,
    resources=DecisionResources(cpus=14),
)
