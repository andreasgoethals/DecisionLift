"""A one-file API decision model plug-in produces features end to end with a fake transport.

No network, no real key: the plug-in subclasses the shared `HostedClient`, the fake HTTP
transport answers in the provider's own schema, the backend decodes it, and the shared guarded
extractor, response decoder and feature-block materialisation run unchanged.
"""

from __future__ import annotations

import json
import sys
import textwrap

import pandas as pd
import pytest

from decisionlift.core import interfaces, registry
from decisionlift.core.metadata import LoadedDataset, extract_metadata
from decisionlift.core.utils.config import load_config
from decisionlift.core.utils.serialization import canonical_json
from decisionlift.features.extraction.extraction import ExtractionLimits, RejectedRetryable
from decisionlift.features.questions.provider import api_preview, response_features
from decisionlift.features.questions.requests import IntendedRequest, build_requests
from decisionlift.features.stores.cache import ResponseCache
from decisionlift.features.stores.features import materialize_cached_block

PLUGIN = '''
"""Acme Decide (example): an API route to an open model, in ONE file."""
import json

from decisionlift.api import (CredentialSpec, HostedBackend, HostedDecisionModel, Pricing,
                              RateLimits)
from decisionlift.core.utils.serialization import digest
from decisionlift.features.questions.provider import QUESTION_ID, semantic_question
from decisionlift.models.decision.hosted.client import HostedClient

MAPPING = "acme-decide-v1"
CREDENTIALS = CredentialSpec(provider="acme_api")


def body(request):
    payload, settings = json.loads(request.payload_json), json.loads(request.settings_json)
    return {"model": settings["model"], "state": payload["state"],
            "question": semantic_question(payload["question"])}


class AcmeClient(HostedClient):
    provider_label = "Acme"
    credentials = CREDENTIALS
    endpoint = "https://api.acme.invalid/v1/decide"
    retryable_statuses = frozenset({429})  # Verified unbilled by the (fictional) provider docs.

    def __init__(self, settings, *, allow_network=False, http=None):
        super().__init__(allow_network=allow_network, http=http)
        self.authorize()


def decode(request, reply):
    settings = json.loads(request.settings_json)
    return {"provider": "acme_api", "model": reply["model"], "version": settings["version"],
            "settings_sha256": digest(settings), "answers": {QUESTION_ID: reply["answer"]},
            "usage": reply["usage"]}


BACKEND = HostedBackend("acme_api", AcmeClient, lambda argv: 0, decode_response=decode,
                        api_mapping_version=MAPPING, request_body=body)


class AcmeDecide(HostedDecisionModel):
    name = "acme_api"
    model = "acme/decide-1"
    revision = "2026-12-01"
    provider = "Acme"
    backend = BACKEND
    credentials = CREDENTIALS
    pricing = Pricing(input_per_million_usd=0.1, output_per_million_usd=0.0)
    rate_limits = RateLimits(requests_per_second=5, max_request_bytes=100_000)
    serves = "liquid"  # The same open model, served through an API.


MODEL = AcmeDecide()
'''


@pytest.fixture
def acme(tmp_path, monkeypatch):
    import decisionlift.models.decision as package

    folder = tmp_path / "plugins"
    folder.mkdir()
    (folder / "acme_api.py").write_text(textwrap.dedent(PLUGIN), encoding="utf-8")
    monkeypatch.setattr(package, "__path__", [*package.__path__, str(folder)])
    for name in ("DECISIONLIFT_ACME_API_API_KEY", "DECISIONLIFT_SECRETS_FILE"):
        monkeypatch.delenv(name, raising=False)
    registry.refresh()
    try:
        yield registry.decision_model("acme_api")
    finally:
        # Forget the temporary module before pytest retires its directory.
        sys.modules.pop(f"{package.__name__}.acme_api", None)
        registry.refresh()


@pytest.fixture
def dataset():
    frame = pd.DataFrame({"text": ["alpha", "beta", "alpha"], "context": [10, 20, 10], "target": [0, 1, 0]})
    official = {"target": "target", "task_type": "cls", "num_classes": 2}
    metadata = extract_metadata(frame, official, dataset_id="fixture", dataset_name="Synthetic",
                                text_columns=["text"])
    return LoadedDataset(frame, metadata, official, {"data_identity": "sha256:fixture"}, [])


class FakeHttp:
    def __init__(self, replies):
        self.calls, self.replies = [], list(replies)

    def request(self, method, url, headers, body=None):
        self.calls.append((method, url, headers, json.loads(body)))
        status, reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return status, {"retry-after": "0"}, json.dumps(reply).encode()


def _settings(model):
    return {"provider": model.name, "model": model.model, "version": model.revision,
            "template_version": "fixture", "api_mapping_version": model.api_mapping_version,
            "request_configuration": {}}


def _bind(request, model):
    return IntendedRequest(request.payload_json, canonical_json(_settings(model)), request.provenance_json)


def test_linked_routes_keep_independent_versions_and_cache_keys(acme, monkeypatch):
    from decisionlift.api import decision_routes

    routes = decision_routes("acme_api")
    assert routes == decision_routes("liquid")
    assert routes["acme_api"] is acme and routes["liquid"].revision != acme.revision
    assert acme.serves_revision is None
    request = IntendedRequest("{}", "{}", "{}")
    local = routes["liquid"]
    local_request = IntendedRequest("{}", canonical_json({
        "provider": local.name, "model": local.model, "version": local.revision,
    }), "{}")
    assert _bind(request, acme).cache_key != local_request.cache_key
    monkeypatch.setattr(acme, "serves_revision", "1" * 40)
    with pytest.raises(ValueError, match="served checkpoint"):
        registry.discover("decision", refresh=True)
    monkeypatch.setattr(acme, "serves_revision", None)
    monkeypatch.setattr(acme, "serves", "missing")
    with pytest.raises(ValueError, match="registered open-weight"):
        registry.discover("decision", refresh=True)


def test_the_one_file_plugin_is_a_hosted_model_everywhere(acme):
    from decisionlift.cli import listing

    assert isinstance(acme, interfaces.HostedDecisionModel) and acme.access == "api"
    assert "acme_api" in registry.select("decision", access="api")
    assert "acme_api" not in registry.decision_models("open_weight")
    assert registry.discover("hosted")["acme_api"] is acme.backend  # no separate HOSTED_BACKEND
    row = next(r for r in listing("decision") if r["name"] == "acme_api")
    assert row["route"] == "API" and row["serves"] == "liquid" and row["revision"] == "2026-12-01"
    jev = next(r for r in listing("decision") if r["name"] == "jev")
    liquid = next(r for r in listing("decision") if r["name"] == "liquid")
    assert jev["route"] == "API" and liquid["route"] == "open weights"


def test_extraction_decode_and_feature_block_without_network(acme, dataset, tmp_path, monkeypatch,
                                                              isolated_output):
    from decisionlift.models.decision.hosted.client import BodySizeEnvelope, extract

    monkeypatch.setenv("DECISIONLIFT_ACME_API_API_KEY", "acme-fake-key")
    cfg = load_config("feature_creation")
    cfg["jev"]["representation"] = "per_column"
    requests = [_bind(build_requests(dataset.features, dataset.metadata, i, cfg, source=dataset.source)[0], acme)
                for i in range(len(dataset.frame))]

    def reply(value):
        return 200, {"model": "acme/decide-1", "answer": {"type": "noul", "noul": value},
                     "usage": {"input_tokens": 50, "output_tokens": 0}}

    http = FakeHttp([(429, {"error": {"code": "rate_limited"}}), reply(0.25), reply(0.75)])
    client = acme.backend.open_client(_settings(acme), allow_network=True, http=http)
    assert "acme-fake-key" not in repr(client)
    limits = ExtractionLimits(0.01, 0.1, 1000, 100, 1_000_000, max_attempts=3,
                              backoff_initial_seconds=0.001, backoff_max_seconds=0.001)
    cache = ResponseCache(tmp_path / "fixture.sqlite3", "fixture")
    extractor, counts = extract(cache, client, limits, requests,
                                validate_context=BodySizeEnvelope(acme.model, acme.rate_limits.max_request_bytes),
                                log=tmp_path / "acme.log")
    # Two unique payloads ("alpha" repeats): one 429 retried after shared backoff, then paid replies.
    assert counts == {"completed": 2, "cache_hit": 1}
    posted = [c for c in http.calls if c[0] == "POST"]
    assert posted[0][3] == api_preview(requests[0]) and posted[0][2]["Authorization"] == "Bearer acme-fake-key"
    assert response_features(requests[1], cache.get(requests[1], kind="verified_response")) == {"p_positive": 0.75}
    log = (tmp_path / "acme.log").read_text(encoding="utf-8")
    assert "acme-fake-key" not in log and "acme-fake-key" not in json.dumps(extractor.observed_response_models())
    with cache._connect() as db:
        assert "acme-fake-key" not in json.dumps(db.execute("SELECT * FROM extraction_jobs").fetchall())
    block = materialize_cached_block(dataset, cfg, cache, provider_settings=_settings(acme))
    identity = block.manifest["identity"]
    assert identity["provider"] == "acme_api" and identity["version"] == "2026-12-01"
    values = block.values.filter(like="p_positive").iloc[:, 0].tolist()
    assert values == [0.25, 0.75, 0.25]


def test_a_mismatched_release_is_not_decoded(acme, dataset):
    cfg = load_config("feature_creation")
    request = build_requests(dataset.features, dataset.metadata, 0, cfg, source=dataset.source)[0]
    settings = {**_settings(acme), "version": "2026-11-01"}
    stale = IntendedRequest(request.payload_json, canonical_json(settings), request.provenance_json)
    reply = {"model": "acme/decide-1", "answer": {"type": "noul", "noul": 0.5}, "usage": {"input_tokens": 1}}
    with pytest.raises(ValueError, match="decoder is not implemented"):
        response_features(stale, reply)


def test_unbilled_rejections_are_retryable_only_when_declared(acme, monkeypatch):
    from decisionlift.models.decision.hosted.client import HostedAPIError

    monkeypatch.setenv("DECISIONLIFT_ACME_API_API_KEY", "acme-fake-key")
    client = acme.backend.open_client({}, allow_network=True, http=FakeHttp([(429, {})]))
    with pytest.raises(RejectedRetryable):
        client.raise_for_status(429, {"retry-after": "2"}, b"{}")
    with pytest.raises(HostedAPIError) as caught:
        client.raise_for_status(500, {}, b'{"error": {"code": "boom", "message": "secret text"}}')
    assert "secret text" not in str(caught.value) and caught.value.code == "boom"
    with pytest.raises(RuntimeError, match="disabled"):
        acme.backend.open_client({}, allow_network=False)
