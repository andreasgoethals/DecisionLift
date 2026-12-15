"""Jev 1.14.0 (Typesafe): hosted decision model `jev`, called through the TypeSafe API.

Use `decisionlift auth --init` for a local template. The standard resolver in
`decisionlift.core.credentials` prefers `TYPESAFE_API_KEY` over local files.
The legacy provider file still works on a workstation.
"""

from decisionlift.core.interfaces import (
    CredentialSpec,
    HostedBackend,
    HostedProvenance,
    Pricing,
    native_response,
)
from decisionlift.features.questions.provider import (
    MAPPING_VERSION,
    pinned_jev_model,
    typesafe_request_body,
)
from decisionlift.models.decision._families import Hosted


def _client(settings, *, allow_network=False):
    from decisionlift.features.extraction.extraction import TypeSafeTransport

    return TypeSafeTransport(settings, allow_network=allow_network)


def _campaign(argv):
    from decisionlift.features.extraction.hosted import main

    return main(argv, transport_factory=_client)


def _pinned(expected, version):
    try:
        pinned_jev_model({"version": version, "model": expected})
    except ValueError:
        return False
    return True


#: Jev pins "1.14.0" and reports "jev-1.14.0"; saved robustness suites hold replay rounds.
PROVENANCE = HostedProvenance("jev_cache", lambda version: f"jev-{version}", _pinned, replays=True)


def _preview(request):
    """The documented TypeSafe call shape (`features.extraction.alternatives.preview`)."""
    return {
        "transport": "TypeSafeClient.system_one",
        "method": "POST",
        "endpoint": "https://api.typesafe.ai/v1/systemone",
        "headers": {
            "Authorization": "Bearer <TYPESAFE_API_KEY>",
            "Content-Type": "application/json",
        },
        "body": typesafe_request_body(request),
        "reference": "https://docs.typesafe.ai/api",
        "live_verified": False,
    }


def _account(key, http=None):
    """Only GET the catalogue. Aliases do not attest a specific serving revision."""
    import json
    from datetime import UTC, datetime

    from decisionlift.core.utils.serialization import digest
    from decisionlift.models.decision.hosted.client import UrllibHttp
    from decisionlift.models.decision.hosted.key_resolution import bearer_headers

    status, _, raw = (http or UrllibHttp(timeout=15)).request(
        "GET", "https://api.typesafe.ai/v1/models", bearer_headers(key))
    if status != 200:
        raise RuntimeError(f"Jev model list returned HTTP {status}")
    models = json.loads(raw)["models"]
    if not isinstance(models, list) or not all(isinstance(m, dict) and m.get("name") for m in models):
        raise ValueError("Invalid catalogue")
    return {"authenticated": True, "inference_performed": False, "pinned_version_access_verified": False,
            "checked_utc": datetime.now(UTC).isoformat(), "model_count": len(models),
            "catalogue_sha256": digest(sorted(models, key=lambda m: m["name"]))}


CREDENTIALS = CredentialSpec(provider="jev", env_var="TYPESAFE_API_KEY", local_file="secrets/typesafe.local.json")
HOSTED_BACKEND = HostedBackend(
    "jev", _client, _campaign, decode_response=native_response, api_mapping_version=MAPPING_VERSION,
    preview=_preview, request_body=typesafe_request_body, native_schema=True, provenance=PROVENANCE,
    credentials=CREDENTIALS, check_account=_account,
)

MODEL = Hosted(
    name="jev",
    probability_decimals=2,  # Observed hosted wire precision.
    model="jev-1.14.0",
    revision="1.14.0",
    provider="Typesafe",
    order=0,
    backend=HOSTED_BACKEND,
    credentials=CREDENTIALS,
    pricing=Pricing(input_per_million_usd=0.042, output_per_million_usd=0,
                    source="https://docs.typesafe.ai/api"),
    checkpoint_settings={
        "model": "jev-1.14.0", "version": "1.14.0", "delivery": "hosted_typesafe",
        "context_tokens": 32000, "input_price_per_million_usd": 0.042,
        "output_price_per_million_usd": 0, "published_requests_per_second": None,
        "published_input_tokens_per_second": None, "limits_are_dynamic": True,
        "account_limits_verified": True, "reference": "https://docs.typesafe.ai/api",
    },
)
