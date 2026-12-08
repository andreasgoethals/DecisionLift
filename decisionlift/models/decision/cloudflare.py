"""Cloudflare/clef-flash (Cloudflare): open-weight decision model `cloudflare`."""

from decisionlift.models.decision._families import DecisionResources, Open

MODEL = Open(
    name="cloudflare",
    model="Cloudflare/clef-flash",
    revision="8b2e5fd17c09fd49bc2880b805d5323ec7ff4ff3",
    provider="Cloudflare",
    order=4,
    resources=DecisionResources(max_batch=8),
)
