"""h2oai/h2o-lightning-4b (H2O.ai): open-weight decision model `h2o`."""

from decisionlift.models.decision._families import DecisionResources, Extended

MODEL = Extended(
    name="h2o",
    model="h2oai/h2o-lightning-4b",
    revision="e7b32490c9d2a994bd75a4d1ea7e45716080175e",
    provider="H2O.ai",
    order=6,
    resources=DecisionResources(),
)
