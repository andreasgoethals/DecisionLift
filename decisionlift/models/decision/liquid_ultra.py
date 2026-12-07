"""Optional hosted Liquid qualification. A model revision and pilot acceptance are required for use."""
from __future__ import annotations

from decisionlift.core.interfaces import HostedBackend


def _client(settings, *, allow_network=False):
    from decisionlift.models.decision.runtimes.liquid_hosted import LiquidTransport

    return LiquidTransport(settings, allow_network=allow_network)


def _campaign(argv):
    from decisionlift.models.decision.runtimes.liquid_hosted import main

    return main(argv)


HOSTED_BACKEND = HostedBackend("liquid_ultra", _client, _campaign)
