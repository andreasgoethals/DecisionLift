"""Create an offline plug-in starter outside the installed catalogue."""

from __future__ import annotations

import keyword
import re
from pathlib import Path

_OPEN = """from decisionlift.api import Loaded, OpenWeightDecisionModel, Resources


class Adapter(OpenWeightDecisionModel):
    name = {name!r}
    model = ""  # Publisher and model ID
    provider = ""
    revision = ""  # Immutable 40-character checkpoint commit
    resources = Resources(gpu="cuda", max_batch=1)
    checkpoint_settings = {{"context_tokens": 0}}  # Replace with the exact positive limit.
    # Set required_tokenizer_files to the files your counter and checkpoint share.

    def counter(self):
        raise NotImplementedError("Return an offline TokenCounter with count_many, limit and identity")

    def stage_tokenizer(self):
        raise NotImplementedError("Stage pinned tokenizer files independently before downloading weights")

    def load(self, folder, counter, candidate, torch) -> Loaded:
        raise NotImplementedError("Return Loaded with runtime and versioned settings")

    def predict(self, client, payload, question):
        raise NotImplementedError("Return the ordered answers and usage in the open-weight response format")


MODEL = Adapter()
"""

_API = """from decisionlift.api import CredentialSpec, HostedBackend, HostedDecisionModel
from decisionlift.models.decision.hosted.client import HostedClient

CREDENTIALS = CredentialSpec(provider={name!r})


class Client(HostedClient):
    credentials = CREDENTIALS
    retryable_statuses = frozenset()  # Add only documented unbilled retries.

    def __init__(self, settings, *, allow_network=False, http=None):
        super().__init__(allow_network=allow_network, http=http)
        raise NotImplementedError("Validate the release and authorise a guarded client")


def body(request):
    raise NotImplementedError("Map the frozen request to the documented offline JSON body")


def decode(request, reply):
    raise NotImplementedError("Check served model and version, preserve answer order and usage")


def campaign(argv):
    raise NotImplementedError("Use budget, retry and rate guards before allowing calls")


class Adapter(HostedDecisionModel):
    name = {name!r}
    model = ""  # Provider model ID
    provider = ""
    revision = ""  # Exact dated release. Keep this route distinct from local weights.
    credentials = CREDENTIALS
    # Declare Pricing and RateLimits from the provider. Keep all keys outside this file.
    backend = HostedBackend(name, Client, campaign, decode_response=decode,
                            api_mapping_version=name + "-v1", request_body=body)


MODEL = Adapter()
"""


def init_model(name: str, access: str, directory: Path) -> Path:
    """Write one importable starter. Blank identifiers prevent premature qualification."""
    if (not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", name) or keyword.iskeyword(name)
            or re.fullmatch(r"con|aux|nul|prn|com[1-9]|lpt[1-9]", name)):
        raise ValueError("Choose a short lower-case Python identifier for the model")
    if access not in {"api", "open_weight"}:
        raise ValueError("Choose open_weight or api")
    target = directory / (name + ".py")
    template = _API if access == "api" else _OPEN
    directory.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as out:
        out.write(template.format(name=name))
    return target
