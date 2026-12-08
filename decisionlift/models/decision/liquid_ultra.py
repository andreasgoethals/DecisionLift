"""Optional hosted Liquid qualification. A model revision and pilot acceptance are required for use."""
from __future__ import annotations

from decisionlift.core.interfaces import HostedBackend, native_response


def _client(settings, *, allow_network=False):
    from decisionlift.models.decision.runtimes.liquid_hosted import LiquidTransport

    return LiquidTransport(settings, allow_network=allow_network)


def _campaign(argv):
    from decisionlift.models.decision.runtimes.liquid_hosted import main

    return main(argv)


def _preview(request):
    from decisionlift.models.decision.runtimes import liquid_hosted

    candidate = liquid_hosted.candidate()
    result = {"transport": "hosted_api", "endpoint": candidate["endpoint"], "model": candidate["model"],
              "version": candidate.get("version"), "live_verified": False}
    if not liquid_hosted.pinned_version_ok(candidate["model"], candidate.get("version")):
        return {**result, "status": "needs_release_pin"}
    return {**result, "body": liquid_hosted.api_preview(liquid_hosted.bind(request, candidate))}


def _request_body(request):
    from decisionlift.models.decision.runtimes import liquid_hosted

    return liquid_hosted.api_preview(request)


def _release_check(settings, evidence):
    from decisionlift.models.decision.runtimes import liquid_hosted

    return liquid_hosted.catalog_matches(settings, evidence)


#: Outside the approved roster: a backend only (no `MODEL`), so no evaluation selects it.
#: Replies use the shared answer schema; each new reply carries model-list release evidence.
HOSTED_BACKEND = HostedBackend(
    "liquid_ultra", _client, _campaign, preview=_preview, request_body=_request_body, native_schema=True,
    decode_response=native_response, api_mapping_version="liquid-decisions-systemone-v2",
    release_check=_release_check, release_checked_mappings=("liquid-decisions-systemone-v2",),
)
