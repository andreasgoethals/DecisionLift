"""Jev 1.14 (Typesafe): the hosted API decision model, called through the hosted client."""

from decisionlift.core.interfaces import HostedBackend
from decisionlift.models.decision._families import Hosted


def _client(settings, *, allow_network=False):
    from decisionlift.features.extraction.extraction import TypeSafeTransport

    return TypeSafeTransport(settings, allow_network=allow_network)


def _campaign(argv):
    from decisionlift.features.extraction.hosted import main

    return main(argv, transport_factory=_client)


HOSTED_BACKEND = HostedBackend("jev", _client, _campaign)
MODEL = Hosted(
    name="jev",
    probability_decimals=2,  # Observed hosted wire precision.
    model="jev-1.14.0",
    version="1.14.0",
    provider="Typesafe",
    order=0,
)
