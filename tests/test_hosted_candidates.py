"""Protocol fixtures only. Never resolve a real credential or open a socket."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from decisionlift.core import interfaces, registry
from decisionlift.core.utils.serialization import canonical_json
from decisionlift.features.questions.provider import QUESTION_ID as ID
from decisionlift.features.questions.provider import (
    api_preview,
    response_features,
    semantic_question,
)
from decisionlift.features.questions.requests import IntendedRequest

FOLDER = Path(__file__).resolve().parents[1] / "extensions" / "hosted_models"
NAMES = sorted(path.stem for path in FOLDER.glob("*.py") if not path.name.startswith("_"))
DATE = "2026-12-22"
PROMPTS = {
    "noul": {"kind": "binary_probability"},
    "choice": {"kind": "choice", "allowed_answers": ["é", 2, "c"]},
    "score": {"kind": "ordered_choice", "allowed_answers": [
        {"score": i, "meaning": "level " + str(i)} for i in range(-4, 5)
    ]},
}


def route(name):
    return importlib.import_module("extensions.hosted_models." + name).SPEC


def pinned(name):
    params = {}
    if name in {"bailian", "microsoft_11"}:
        params["resource"] = "mock-resource"
    if name == "microsoft_11":
        params["deployment"] = "test-deployment"
    return route(name).pin("test-release-3", DATE, **params)


def bind(model, kind, **overrides):
    payload = {"state": {"text": {"field": "Résumé €"}}, "question": dict(PROMPTS[kind], text="Predict")}
    settings = dict(provider=model.name, model=model.model, version=model.revision,
                    api_mapping_version=model.api_mapping_version, request_configuration={})
    return IntendedRequest(canonical_json(payload), canonical_json({**settings, **overrides}), "{}")


@pytest.fixture(scope="module")
def plugins(tmp_path_factory):
    # Exercise genuine external discovery and the same check as an installed plug-in.
    with pytest.MonkeyPatch.context() as patch:
        folder = tmp_path_factory.mktemp("offline_contracts")
        for name in NAMES:
            kwargs = ", resource='mock-resource'" if name in {"bailian", "microsoft_11"} else ""
            if name == "microsoft_11":
                kwargs += ", deployment='test-deployment'"
            (folder / f"{name}.py").write_text(
                f"from extensions.hosted_models.{name} import SPEC\n"
                f"MODEL = SPEC.pin('test-release-3', '{DATE}'{kwargs})\n", encoding="utf-8"
            )
        patch.setenv(registry.INCLUDE_ENV, str(folder))
        registry.refresh()
        yield registry.decision_models("api")
    registry.refresh()


def test_unqualified_providers_are_preview_only(monkeypatch):
    assert set(NAMES) == {"jev_116", "luna", "gemini_decision_2", "mercury_decide", "celeris_11", "subq_snap", "kettei_fat", "sage", "decide_11", "solar_decide", "solon", "bailian", "microsoft_11"}
    monkeypatch.setenv(registry.INCLUDE_ENV, str(FOLDER))
    registry.refresh()
    try:
        assert set(NAMES).isdisjoint(registry.decision_models())
        for name in NAMES:
            candidate = registry.discover("hosted")[name + "_preview"]
            preview = candidate.preview(bind(pinned(name), "noul"))
            assert not preview["live_verified"] and preview["status"] == "needs_release_pin"
            assert candidate.campaign([]) == 0
            with pytest.raises(ValueError):
                candidate.open_client({}, allow_network=True)
            with pytest.raises(ValueError):
                route(name).pin(route(name).model, DATE)
    finally:
        registry.refresh()


def sample(model, kind, request):
    question = semantic_question(json.loads(request.payload_json)["question"])
    protocol = model.spec.protocol
    p = ({"c000": 0.1, "c001": 0.8, "c002": 0.1} if kind == "choice"
         else {str(i): 1.0 if i == 6 else 0.0 for i in range(9)})
    ans = {"type": kind, "confidence": 0.8}
    if kind == "noul":
        ans["noul"] = 0.81
    elif kind == "choice":
        ans.update(probabilities=p, choice="c001")
    else:
        ans.update(probabilities=p, score=6.0, legend=dict(zip(p, question["criteria"])))
    reply = {"model": model.model, "usage": {"input_tokens": 23, "output_tokens": 0}}
    if protocol == "openai":
        ans["name"] = ID
        if kind == "noul":
            ans = {"name": ID, "type": "predicate", "probability": 0.81}
        elif kind == "score":
            ans.pop("legend")
            ans["probabilities"] = [dict(value=int(k), label=k, probability=v) for k, v in p.items()]
        else:
            ans["probabilities"] = [dict(value=k, probability=v) for k, v in reversed(p.items())]
        return dict(reply, answers=[ans])
    if protocol == "sqwish":
        if kind == "noul":
            ans = dict(kind="binary", probabilities={"no": 0.19, "yes": 0.81}, top="yes", p_top=0.81)
        elif kind == "choice":
            ans = dict(kind="single", probabilities=p, top="c001", p_top=0.8)
        else:
            ans = dict(kind="ordinal", probabilities=p, top="6", p_top=1.0, expected_level=6)
        return dict(reply, decisions={ID: ans})
    if protocol == "gemini":
        reply["usage"] = {"total_input_tokens": 23, "total_output_tokens": 0}
    return dict(reply, answers={ID: ans})


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("kind", PROMPTS)
def test_request_and_response(name, kind, plugins):
    model = plugins[name]
    assert isinstance(model, interfaces.HostedDecisionModel)
    assert not interfaces.check_decision_model(model)["inference_tested"]
    request = bind(model, kind)
    body = api_preview(request)
    assert body == model.preview(request)["body"]
    encoded = json.dumps(body, ensure_ascii=False)
    assert "Résumé" in encoded and "Predict" in encoded and ID in encoded
    if kind == "score":
        assert "level -4" in encoded and "level 4" in encoded
    if name == "microsoft_11":
        assert body["model"] == "test-deployment"
    raw = sample(model, kind, request)
    result = response_features(request, raw)
    if kind == "score":
        assert result["expected_direction"] == 2 and result["p_6"] == 1
    elif kind == "choice":
        assert result["p_c001"] == 0.8 and result["p_c000"] == 0.1
    else:
        assert result == {"p_positive": 0.81}
    for stale in ({"version": "another"}, {"request_configuration": {"other": True}}):
        with pytest.raises(ValueError):
            response_features(bind(model, kind, **stale), raw)
    raw["model"] = "wrong"
    with pytest.raises(ValueError):
        response_features(request, raw)


@pytest.mark.parametrize("name", NAMES)
def test_transport_with_a_fake_key(name, monkeypatch, plugins):
    model = plugins[name]
    request = bind(model, "choice")
    settings = json.loads(request.settings_json)
    wire = api_preview(request)
    with pytest.raises(RuntimeError, match="disabled"):
        model.backend.open_client(settings)
    monkeypatch.setenv(model.spec.env, "fixture-secret")

    class Fixture:
        def request(self, method, url, headers, body):
            assert url.startswith("https://") and method == "POST"
            assert json.loads(body) == wire
            expected = "Bearer fixture-secret" if model.spec.auth == "Authorization" else "fixture-secret"
            assert headers[model.spec.auth] == expected
            assert ("Authorization" in headers) == (model.spec.auth == "Authorization")
            if name == "kettei_fat":
                assert headers["Idempotency-Key"]
            payload = sample(model, "choice", request)
            if name == "sage":
                payload = {"answers": payload.pop("answers"), "meta": payload}
            return 200, {}, json.dumps(payload).encode()

    client = model.backend.open_client(settings, allow_network=True, http=Fixture(), dispatch_scope="test")
    with pytest.raises(RuntimeError, match="Authorize"):
        client.evaluate(request)
    client.authorize()
    assert "fixture-secret" not in repr(client) + json.dumps(wire)
    with pytest.raises(ValueError):
        client.evaluate(bind(model, "choice", version="other"))
    result = client.evaluate(request)
    assert result["usage"]["input_tokens"] == 23
    assert result.release_evidence["reported_version"] is None
    assert not model.decode_response(request, result)["release_observed"]
    model.body_limit(8192)(request)
    assert response_features(request, result)["p_c001"] == 0.8


def test_sage_envelopes_use_same_model_and_usage(plugins):
    from extensions.hosted_models._shared import Receipt

    model = plugins["sage"]
    request = bind(model, "choice")
    raw = sample(model, "choice", request)
    nested = {"answers": raw["answers"], "meta": {"model": raw["model"], "usage": raw["usage"]}}
    assert response_features(request, nested) == response_features(request, raw)
    assert model._envelope(nested)["usage"] == nested["meta"]["usage"]
    assert "usage" not in nested
    versioned = {**nested, "meta": {**nested["meta"], "version": model.revision}}
    saved = Receipt(model, versioned)
    assert saved["version"] == saved.release_evidence["reported_version"] == model.revision
    older = dict(saved)
    del older["version"]
    assert response_features(request, older) == response_features(request, saved)
    with pytest.raises(ValueError):
        response_features(request, dict(saved, version="different"))
    conflict = Receipt(model, {**versioned, "version": "another"})
    assert conflict.release_evidence["reported_version"] is None and conflict["usage"] is None
    for extra in ({"model": "other"}, {"usage": {}}, {"meta": []}, {"meta": {"version": "different"}}):
        with pytest.raises(ValueError):
            response_features(request, {**nested, **extra})


def test_reject_ambiguous_evidence(plugins):
    for name in ("bailian", "microsoft_11"):
        for bad in ("user@example.com", "x/y", "host.x", "../", "a:5"):
            with pytest.raises(ValueError, match="resource"):
                route(name).pin("fixture", DATE, resource=bad)
    m = plugins["luna"]
    req = bind(m, "score")
    reply = sample(m, "score", req)
    row = reply["answers"][0]["probabilities"][1]
    for key, bad in [("label", "2"), ("value", True), ("probability", float("nan"))]:
        with pytest.raises(ValueError):
            response_features(req, dict(reply, answers=[dict(reply["answers"][0], probabilities=[
                {**entry, key: bad} if entry is row else entry for entry in reply["answers"][0]["probabilities"]
            ])]))
    reply["answers"][0]["probabilities"].append(row)
    with pytest.raises(ValueError, match="Repeated"):
        response_features(req, reply)
    with pytest.raises(ValueError, match="Refusal"):
        response_features(req, dict(reply, answers=[dict(name=ID, type="refusal")]))
    with pytest.raises(ValueError):
        response_features(req, dict(reply, answers=reply["answers"] * 2))
    assert bind(m, "score").cache_key != bind(route("luna").pin("fixture", DATE), "score").cache_key

def test_supplementary_release_evidence_does_not_change_paid_request():
    spec = route("jev_116")
    old = spec.pin("test-release-3", DATE)
    reviewed = spec.pin("test-release-3", "2026-12-23", reported_model="versioned-id")
    req = bind(old, "choice")
    assert req.cache_key == bind(reviewed, "choice").cache_key
    raw = sample(old, "choice", req)
    with pytest.raises(ValueError, match="mismatched"):
        reviewed.decode_response(req, raw)
    decoded = reviewed.decode_response(req, dict(raw, model="versioned-id", version=reviewed.revision))
    assert decoded["release_observed"] and decoded["checked_on"] == "2026-12-23"
    with pytest.raises(ValueError, match="precision"):
        spec.pin("test-release-3", DATE, probability_decimals=2)
    with pytest.raises(ValueError, match="distinct"):
        spec.pin("current", DATE)


def test_sqwish_dispatch_is_stable_across_recovery_and_distinct_per_replay(plugins):
    model = plugins["kettei_fat"]
    request = bind(model, "choice")
    settings = json.loads(request.settings_json)
    seen = []

    class Recording:
        def request(self, method, url, headers, body):
            seen.append(headers["Idempotency-Key"])
            return 200, {}, json.dumps(sample(model, "choice", request)).encode()

    with pytest.raises(ValueError, match="scope"):
        model.backend.open_client(settings, allow_network=True, http=Recording())
    for attempt in ("first", "first", "a2-replay-1"):
        client = model.backend.open_client(settings, allow_network=True, http=Recording(), dispatch_scope=attempt)
        client.authorize(api_key="fixture-secret")
        client.evaluate(request)
    assert seen[0] == seen[1] != seen[2]

@pytest.mark.parametrize(("name", "extra", "expected"), [
    ("sage", {"meta": {"model": "conflict"}}, "ambiguous_usage"),
    ("gemini_decision_2", {"usage": {"total_input_tokens": 2, "input_tokens": 4}}, "ambiguous_usage"),
    ("gemini_decision_2", {"usage": {"total_input_tokens": True}}, "ambiguous_usage"),
    ("gemini_decision_2", {"model": None}, "invalid_response"),
])
def test_paid_replies_are_saved_before_validation(name, extra, expected, plugins, tmp_path, isolated_output):
    from dataclasses import replace

    from decisionlift.features.extraction.extraction import DatasetExtractor, ExtractionLimits
    from decisionlift.features.stores.cache import ResponseCache

    model = plugins[name]
    req = replace(bind(model, "choice"), provenance_json='{"dataset_id":"test"}')
    settings = json.loads(req.settings_json)
    raw = {**sample(model, "choice", req), **extra}
    if raw.get("model") is None:
        raw.pop("model")
    sent = []

    class Recording:
        def request(self, method, url, headers, body):
            sent.append(url)
            return 200, {}, json.dumps(raw).encode()

    client = model.backend.open_client(settings, allow_network=True, http=Recording())
    client.authorize(api_key="fixture-secret")
    cache = ResponseCache(tmp_path / "ledger.sqlite3", "test")
    for _ in range(2):
        extractor = DatasetExtractor(cache, client, ExtractionLimits(1, .042, 64000, 1, 100000),
                                     validate_context=model.body_limit(8192))
        assert extractor.evaluate(req) == expected
    assert len(sent) == 1
    with cache._connect() as db:
        raw_json, reserved, spent = db.execute(
            "SELECT raw_response_json,reserved_usd,spent_usd FROM extraction_jobs"
        ).fetchone()
    assert json.loads(raw_json)["provider_response"] == raw
    assert (reserved > 0) == (expected == "ambiguous_usage")
    assert (spent > 0) == (expected == "invalid_response")

# The v1 mapping covers the canonical request body, including exact option order
# and score descriptions. Bump that mapping before changing these fixture hashes.
@pytest.mark.parametrize(("name", "expected"), [
    ("jev_116", "5f608d466d6634b52d9fa5206973f63c9b04b68290435b05ba5b286008b43d7a"),
    ("luna", "9ae526ea5cf5a4c0b944abc0f3e3e8847f85e81b17ccc7eb3c6bcbaeefeded42"),
    ("gemini_decision_2", "6c9e6e454b191819cc58572263728280223c72fcea03a34b4df588252abb9fde"),
    ("kettei_fat", "1cf91e2e7d9f86f9be02de0c15addb03f0be768d380e4aac8b4aa0a521796d63"),
    ("microsoft_11", "2301174070f5e96c966ce634cfa1eaeb67a247830cdb131ec5e312a99c9ee5c5"),
])
def test_wire_v1_golden_requests(name, expected):
    from decisionlift.core.utils.serialization import digest

    model = pinned(name)
    bodies = [model.spec.body(bind(model, kind), model.deployment) for kind in PROMPTS]
    assert "-v1-" in model.api_mapping_version
    assert digest(bodies) == expected


@pytest.mark.parametrize("name", ["luna", "kettei_fat"])
def test_failed_native_answer_cannot_become_a_successful_feature(plugins, name):
    model = plugins[name]
    request = bind(model, "choice")
    reply = sample(model, "choice", request)
    answer = reply["answers"][0] if name == "luna" else reply["decisions"][ID]
    answer["error"] = "incomplete"
    with pytest.raises(ValueError, match="error"):
        response_features(request, reply)
    if name == "kettei_fat":
        del answer["error"]
        answer["p_top"] = 0.1
        with pytest.raises(ValueError, match="probability"):
            response_features(request, reply)
