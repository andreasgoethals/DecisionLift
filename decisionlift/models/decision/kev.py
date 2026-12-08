"""jaredpalmer/kev-27b (Jared Palmer): open-weight decision model `kev`."""

from decisionlift.models.decision._families import DecisionResources, Extended

MODEL = Extended(
    name="kev",
    model="jaredpalmer/kev-27b",
    revision="af0e6d551bdc2cc724f3e9d7a8bee1cd4fb8f7bf",
    provider="Jared Palmer",
    order=8,
    resources=DecisionResources(cpus=14),
)
