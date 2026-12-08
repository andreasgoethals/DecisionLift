"""bespokelabs/Bespoke-Nimble-9B (Bespoke Labs): open-weight decision model `nimble`."""

from decisionlift.models.decision._families import DecisionResources, Extended

MODEL = Extended(
    name="nimble",
    model="bespokelabs/Bespoke-Nimble-9B",
    revision="bd792f44ec8e265be861bfcdf4e05967ffe0e858",
    provider="Bespoke Labs",
    order=10,
    resources=DecisionResources(),
)
