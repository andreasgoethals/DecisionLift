"""Microsoft microsoft-decision-1.1. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "microsoft_11", "Microsoft", "microsoft-decision-1.1",
    "https://{resource}.services.ai.azure.com/providers/microsoft/v1/systemone", "AZURE_API_KEY",
    protocol="systemone", auth="api-key", uses_deployment=True,
)
HOSTED_BACKEND = SPEC.candidate()
