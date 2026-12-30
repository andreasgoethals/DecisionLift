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
DATE = "2026-12-27"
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
    assert set(NAMES) == {
        "bailian", "celeris_11", "decide_11", "drex_max_25", "gemini_decision_1", "gemini_decision_2",
        "gemini_decision_1_openrouter", "gemini_decision_2_openrouter",
        "heygen_decision_1", "jev_116", "kettei_chub", "kettei_fat",
        "liquid_d13", "liquid_d13_ultra", "luna", "mercury_decide",
        "microsoft_11", "morph_reflex", "pplx_decider_13", "pplx_decider_13_free",
        "sage", "scaledown_classify_1",
        "solar_decide", "solon", "subq_snap",
    }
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


def test_solon_uses_the_serverless_deployment_not_the_checkpoint_label():
    model = pinned("solon")
    request = bind(model, "choice")
    body = model._body(request)
    assert body["model"] == "/deployments/serverless/Sciforium/Solon-1.0"
    assert model.spec.preview(request)["body"] == body
    assert model.reported_model == "Sciforium/Solon-1.0"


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
    if protocol == "heygen":
        return {"data": {**reply, "answers": {ID: ans}}}
    if model.name.endswith("_openrouter"):
        reply["provider"] = "Google AI Studio"
        reply["usage"].update(cost=0.0000023, is_byok=False)
        ans.pop("legend", None)
    if model.name == "pplx_decider_13_free":
        reply["provider"] = "Perplexity"
        reply["usage"].update(cost=0, is_byok=False)
        ans.pop("legend", None)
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


def test_celeris_preserves_two_decimal_scores_and_requires_unit_mass(plugins):
    model = plugins["celeris_11"]
    request = bind(model, "score")
    reply = sample(model, "score", request)
    answer = reply["answers"][ID]
    weights = [0.01, 0.01, 0.01, 0.02, 0.90, 0.03, 0.01, 0.01, 0.00]
    answer.update(probabilities={str(i): w for i, w in enumerate(weights)}, score=3.97, confidence=0.89)
    features = response_features(request, reply)
    assert [features[f"p_{i}"] for i in range(9)] == weights
    assert features["expected_direction"] == pytest.approx(-0.03)

    # Dropping mass at level zero leaves the weighted sum unchanged.
    answer["probabilities"]["0"] = 0.0
    with pytest.raises(ValueError, match="sum to one"):
        response_features(request, reply)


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
            if model.spec.protocol == "sqwish":
                assert headers["Idempotency-Key"]
                assert wire["fallback"] == "none"
            if name == "drex_max_25":
                assert headers["X-Nace-Legend"] == "object"
            else:
                assert "X-Nace-Legend" not in headers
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

def test_jev_116_independently_rounded_score_preserves_the_original_probabilities(plugins):
    model = plugins["jev_116"]
    request = bind(model, "score")
    reply = sample(model, "score", request)
    answer = reply["answers"][ID]
    values = [0, 0, .01, .02, .13, .33, .28, .23, 0]
    answer.update(probabilities={str(i): p for i, p in enumerate(values)}, score=5.53)
    original = canonical_json(reply)
    assert response_features(request, reply)["expected_direction"] == pytest.approx(1.54)
    assert canonical_json(reply) == original and model.precision_evidence
    answer["score"] = 5.8
    with pytest.raises(ValueError, match="inconsistent"):
        response_features(request, reply)
    # A full-precision distribution with the same discrepancy still fails.
    answer.update(score=5.53)
    answer["probabilities"].update({"4": .1301, "5": .3299})
    with pytest.raises(ValueError, match="inconsistent"):
        response_features(request, reply)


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
    *[("luna", {"usage": {"input_tokens": 23, "input_tokens_details": details}}, "ambiguous_usage")
      for details in ({"cached_tokens": 3}, {"cache_write_tokens": 1}, {"cached_tokens": False}, None)],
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

def test_luna_confirmed_plain_input_keeps_the_native_reply(plugins):
    model = plugins["luna"]
    req = bind(model, "choice")
    raw = sample(model, "choice", req)
    raw["usage"]["input_tokens_details"] = {"cache_write_tokens": 0, "cached_tokens": 0}
    assert model.ledger_reply(raw) == raw
    assert response_features(req, raw)["p_c001"] == 0.8
    raw["usage"]["input_tokens_details"]["cache_write_tokens"] = 1
    with pytest.raises(ValueError):
        response_features(req, raw)


def test_luna_explicit_mode_preserves_input_and_avoids_cache_charges():
    from decisionlift.core.utils.serialization import digest

    model = pinned("luna")
    bodies = [model.spec.body(bind(model, kind)) for kind in PROMPTS]
    assert "-v2-uncached-" in model.api_mapping_version
    assert digest(bodies) == "fbea3e2f0afc222dcd960c1b9f1cbe136df277d4f83f5998ca265d0a2850023d"
    for body in bodies:
        assert body.pop("prompt_cache_options") == {"mode": "explicit"}
        assert "prompt_cache_breakpoint" not in body
    assert digest(bodies) == "9ae526ea5cf5a4c0b944abc0f3e3e8847f85e81b17ccc7eb3c6bcbaeefeded42"


# The v1 mapping covers the canonical request body, including exact option order
# and score descriptions. Bump that mapping before changing these fixture hashes.
@pytest.mark.parametrize(("name", "expected"), [
    ("liquid_d13", "4e2aa7b364ef6c40dd44f63d3f355f28bc9bcb5840cdfa72f20c6474c2e74399"),
    ("liquid_d13_ultra", "5645d98000ba074d1dadf630c7a7d575f72dba79d14f55379082d016bf19417e"),
    ("jev_116", "5f608d466d6634b52d9fa5206973f63c9b04b68290435b05ba5b286008b43d7a"),
    ("gemini_decision_1", "65398a2f8c2711e0dddeb9913fb290379e16485e5f40ae27b0e6ded6275c6a0b"),
    ("gemini_decision_2", "6c9e6e454b191819cc58572263728280223c72fcea03a34b4df588252abb9fde"),
    ("microsoft_11", "2301174070f5e96c966ce634cfa1eaeb67a247830cdb131ec5e312a99c9ee5c5"),
    ("drex_max_25", "31344dcd9a9e27840fddb134d06570f59c3050dd7e272e1decf9c1b26dce4482"),
    ("scaledown_classify_1", "fc65b36f829f735f632b4f77edee70eb30922474d2f579c43013286012a02d49"),
    ("pplx_decider_13", "a6f2c6ad4d64277a3acc1c5b4a1ba71737e4f99294986ef0705e250031681125"),
    ("pplx_decider_13_free", "9e9740a46f96603cc386a31229441bc8180b2ea57abfd33a7a25f91b4def67a8"),
    ("morph_reflex", "44adaa4aede00105ca2a01eafa594b38d99377bc0810ec0f44cee0bb5868f7e7"),
    ("heygen_decision_1", "568b98fb691841b409f3bdbeeb8f297bf9e5aa5372091eda30b73eb6c1f7b5bd"),
])
def test_wire_v1_golden_requests(name, expected):
    from decisionlift.core.utils.serialization import digest

    model = pinned(name)
    bodies = [model.spec.body(bind(model, kind), model.deployment) for kind in PROMPTS]
    assert "-v1-" in model.api_mapping_version
    assert digest(bodies) == expected


@pytest.mark.parametrize(("name", "expected"), [
    ("kettei_fat", "4407d736d083cdaa713e79b3e58190a95016206b462227c46129f982d2ad9293"),
    ("kettei_chub", "0fbbe87479276c04541fc1f0d47dfc20314848570d652e290a693e867e885ac5"),
])
def test_sqwish_never_substitutes_another_model(plugins, name, expected):
    from decisionlift.core.utils.serialization import digest

    model = plugins[name]
    bodies = [model.spec.body(bind(model, kind)) for kind in PROMPTS]
    assert all(b["fallback"] == "none" and b["model"] == model.model for b in bodies)
    assert "-v2-no-fallback-" in model.api_mapping_version
    assert digest(bodies) == expected
    request = bind(model, "choice")
    reply = sample(model, "choice", request)
    reply["fallback"] = {"from": model.model, "to": "kettei-core", "reason": "capacity"}
    with pytest.raises(ValueError, match="fallback"):
        response_features(request, reply)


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


@pytest.mark.parametrize("release", ["1", "2"])
def test_request_only_decoder_rejects_identity_changes(release):
    spec = route(f"gemini_decision_{release}")
    with pytest.raises(ValueError, match="Request-only"):
        spec.pin(release, DATE, request_only=True, reported_model="alias")
    model = spec.pin(release, DATE, request_only=True)
    req = bind(model, "choice")
    assert model._body(req)["model"] == f"gemini-decision-{release}"
    answer = sample(model, "choice", req)
    del answer["model"]
    decoded = model.backend.decode_response(req, answer)
    assert decoded["reported_model"] is None and not decoded["release_observed"]
    for field in ("version", "model", "modelVersion", "model_id", "model_version"):
        with pytest.raises(ValueError, match="Unexpected identity"):
            model.backend.decode_response(req, {**answer, field: "another"})


@pytest.mark.parametrize("name", ["scaledown_classify_1", "pplx_decider_13"])
def test_text_only_state_roundtrips_all_fields(name, plugins):
    model = plugins[name]
    request = bind(model, "choice")
    row = {"text": {"field": "Résumé €", "brand": "A, B"}, "another": ["a", "b"]}
    payload = {**json.loads(request.payload_json), "state": row}
    multi = IntendedRequest(canonical_json(payload), request.settings_json, "{}")
    value = model.spec.body(multi)["state"]
    if name == "scaledown_classify_1":
        assert set(value) == {"text"}
        value = value["text"]
    assert json.loads(value) == row


def test_nested_release_and_billing_cannot_be_substituted(plugins):
    model = plugins["heygen_decision_1"]
    request = bind(model, "noul")
    raw = sample(model, "noul", request)
    saved = model.ledger_reply(raw)
    assert saved["provider_response"] == raw and saved["usage"]["input_tokens"] == 23
    for invalid in (
        {"data": {**raw["data"], "model": "heygen-decision-1-turbo"}},
        {"data": {**raw["data"], "error": "failed"}},
        {**raw, "usage": {"input_tokens": 0}},
        {**saved, "usage": {"input_tokens": 0}},
        {"data": []},
    ):
        with pytest.raises(ValueError):
            model.decode_response(request, invalid)
    assert model.ledger_reply({**raw, "model": "other"})["usage"] is None


@pytest.mark.parametrize(("name", "status"), [
    ("drex_max_25", 429), ("celeris_11", 429), ("jev_116", 529),
    ("liquid_d13", 429), ("liquid_d13_ultra", 429),
])
def test_only_documented_rejections_use_bounded_backoff(plugins, name, status):
    from decisionlift.features.extraction.extraction import AccountCreditError, RejectedRetryable
    from decisionlift.models.decision.hosted.client import HostedAPIError

    model = plugins[name]
    settings = json.loads(bind(model, "choice").settings_json)
    client = model.backend.open_client(settings, allow_network=True, http=object())
    with pytest.raises(RejectedRetryable) as rejected:
        client.raise_for_status(status, {"retry-after": "4"}, b'{"error":{"code":"overloaded_error"}}')
    assert rejected.value.pause_status is None and rejected.value.retry_after_seconds == 4
    with pytest.raises(AccountCreditError):
        client.raise_for_status(402, {}, b'{}')
    with pytest.raises(HostedAPIError):
        client.raise_for_status(503, {}, b'{}')
    if status == 529:
        from decisionlift.api import is_gateway_error

        for response in (b"", b"gateway error", b"{}", b'{"detail":"Server overloaded. Please retry."}'):
            with pytest.raises(HostedAPIError) as interrupted:
                client.raise_for_status(status, {}, response)
            assert not is_gateway_error(interrupted.value)
            assert is_gateway_error(interrupted.value, include_overload=True)
        for response in (
            b'{"answers":[]}', b'{"usage":{}}', b'{"error":"limit","cost":1}',
            b'{"detail":"overload","usage":{}}', b'{"detail":"Account overloaded"}',
            b'{"detail":"overloaded but charged"}', b'{"detail":{"error":"overload"}}',
            b'{"detail":"unauthorized"}', b'{"detail":"overload","answers":[]}',
        ):
            with pytest.raises(HostedAPIError) as unexpected:
                client.raise_for_status(status, {}, response)
            assert not is_gateway_error(unexpected.value, include_overload=True)
        assert not is_gateway_error(HostedAPIError(529), include_overload=True)
        with pytest.raises(HostedAPIError):
            client.raise_for_status(429, {}, b'{"error":"unknown throttle"}')
    for field in ("usage", "charge", "cost", "answers", "input_tokens", "charged_usd"):
        for body in ({"error": "limit", field: 19}, {"error": {field: 19}}):
            with pytest.raises(HostedAPIError):
                client.raise_for_status(status, {}, json.dumps(body))


def test_nace_requires_echo_and_preserves_output_token_usage():
    spec = route("drex_max_25")
    strict = spec.pin("v2.5", "2026-12-27")
    with pytest.raises(ValueError, match="Request-only"):
        spec.pin("v2.5", "2026-12-27", request_only=True)
    req = bind(strict, "choice")
    raw = sample(strict, "choice", req)
    raw["usage"]["output_tokens"] = 45
    decoded = strict.decode_response(req, raw)
    assert decoded["reported_model"] == spec.model and decoded["usage"]["output_tokens"] == 45
    del raw["model"]
    with pytest.raises(ValueError):
        strict.decode_response(req, raw)


@pytest.mark.parametrize("release", [1, 2])
def test_gemini_gateway_keeps_routes_prices_and_receipts_separate(plugins, release):
    model = plugins[f"gemini_decision_{release}_openrouter"]
    direct = plugins[f"gemini_decision_{release}"]
    req = bind(model, "score")
    assert req.cache_key != bind(direct, "score").cache_key
    wire = model.preview(req)["body"]
    assert wire["model"] == f"google/gemini-decision-{release}"
    assert wire["provider"] == {
        "only": ["google-ai-studio"], "allow_fallbacks": False, "data_collection": "deny",
        "max_price": {"prompt": 0.1, "completion": 0, "request": 0},
    }
    with pytest.raises(ValueError):
        model.spec.body(req, "other")
    with pytest.raises(ValueError):
        model.spec.pin("test-release-3", DATE, request_only=True)
    raw = sample(model, "score", req)
    assert response_features(req, raw)["p_6"] == 1
    assert "legend" not in raw["answers"][ID]
    for field in ("provider", "model", "usage"):
        with pytest.raises(ValueError):
            response_features(req, {k: v for k, v in raw.items() if k != field})
    with pytest.raises(ValueError):
        response_features(req, {**raw, "provider": "Google"})
    for override in ({"cost": None}, {"cost": 0}, {"cost": False}, {"cost": 0.001},
                     {"is_byok": True}, {"is_byok": None}, {"input_tokens": True},
                     {"input_tokens": 0}, {"output_tokens": -1}):
        bad = {**raw, "usage": {**raw["usage"], **override}}
        assert model.ledger_reply(bad)["usage"] is None
        with pytest.raises(ValueError):
            response_features(req, bad)


def test_decider_free_route_requires_explicit_free_and_private_routing(plugins):
    model = plugins["pplx_decider_13_free"]
    req = bind(model, "score")
    body = model.spec.body(req)
    assert body["model"] == "perplexity/pplx-decider-v1.3:free"
    assert body["provider"] == {
        "only": ["perplexity"], "allow_fallbacks": False,
        "max_price": {"prompt": 0, "completion": 0, "request": 0},
        "data_collection": "deny", "zdr": True,
    }
    with pytest.raises(ValueError):
        model.spec.body(req, "perplexity/pplx-decider-v1.3")
    raw = sample(model, "score", req)
    assert response_features(req, raw)["p_6"] == 1
    assert "legend" not in raw["answers"][ID]
    for v in (None, 0.001, "0", False):
        with pytest.raises(ValueError):
            response_features(req, {**raw, "usage": {**raw["usage"], "cost": v}})
    with pytest.raises(ValueError):
        response_features(req, {**raw, "usage": {**raw["usage"], "is_byok": True}})
    with pytest.raises(ValueError):
        response_features(req, {**raw, "provider": "Other"})
    for override in ({"legend": {"0": "inconsistent"}}, {"probabilities": {}}):
        with pytest.raises(ValueError):
            response_features(req, {**raw, "answers": {ID: {**raw["answers"][ID], **override}}})


@pytest.mark.parametrize(("name", "case"), [
    ("luna", "conflict"), ("gemini_decision_2", "conflict"), ("sage", "conflict"),
    ("pplx_decider_13_free", "price"), ("gemini_decision_1_openrouter", "price"),
    ("gemini_decision_2_openrouter", "price"),
    *[(provider, case) for provider in ("sage", "gemini_decision_1", "heygen_decision_1")
      for case in ("missing_versioned", "invalid_input")],
])
@pytest.mark.parametrize("replay", [False, True], ids=["features", "a2"])
def test_reviewed_usage_only_release_is_offline_and_keeps_the_native_answer(
    name, case, plugins, tmp_path, isolated_output, replay,
):
    from dataclasses import replace
    from types import SimpleNamespace

    from decisionlift.core.utils.serialization import digest, file_sha256, write_json
    from decisionlift.evaluations.A import robustness
    from decisionlift.features.extraction import recovery
    from decisionlift.features.extraction.extraction import DatasetExtractor, ExtractionLimits
    from decisionlift.features.extraction.hosted_usage import read_usage
    from decisionlift.features.stores.cache import ResponseCache

    model = plugins[name]
    req = replace(bind(model, "choice"), provenance_json='{"dataset_id":"test"}')
    settings = json.loads(req.settings_json)
    raw = sample(model, "choice", req)
    if case == "price":
        raw["usage"]["cost"] = 1.0
        with pytest.raises(ValueError, match="billing route"):
            model.spec.validate_reviewed_route({"usage": {"is_byok": True}})
    elif case == "missing_versioned":
        raw.get("data", raw).update(version=model.revision, usage=None)
    elif case == "invalid_input":
        raw.get("data", raw)["usage"] = {"input_tokens": True}
    elif name == "luna":
        raw["usage"]["input_tokens_details"] = {"cached_tokens": 3}
    elif name == "sage":
        raw["meta"] = {"usage": {"input_tokens": 42}}
    else:
        raw["usage"].update(total_input_tokens=42, input_tokens=23)
    sent = []

    class Recording:
        def request(self, method, url, headers, body):
            sent.append(url)
            return 200, {}, json.dumps(raw).encode()

    client = model.backend.open_client(settings, allow_network=True, http=Recording())
    client.authorize(api_key="fixture-secret")
    db_path = tmp_path / ("c" * 64) / "stores" / "test.sqlite3"
    cache = ResponseCache(db_path, "test")
    rate = getattr(model.spec, "max_input_rate", None) or .042  # Free routes reserve a list-price equivalent.
    limits = ExtractionLimits(1, rate, 64000, 1, 100000)

    if replay:
        from study.hosted_trials import HostedTrials

        original = req
        campaign = SimpleNamespace(settings=settings, model=model, root=tmp_path)
        item = {"dataset_id": "test", "input_set_id": "source"}
        worker = DatasetExtractor(cache, client, limits, validate_context=model.body_limit(8192))
        trials = HostedTrials(campaign, item, False, worker, meaning=True)
        trials.start(dict(study="meaning_swap", provider=name, settings=digest(settings), pilot=False,
                          source="source", dataset="test"))
        req = trials._tag(original, "original")

    def evaluate():
        return DatasetExtractor(cache, client, limits, validate_context=model.body_limit(8192)).evaluate(req)

    assert evaluate() == "ambiguous_usage"
    (job,) = recovery.inspect(db_path)
    raw_projection = model.ledger_reply(raw)
    if case == "missing_versioned":
        assert raw_projection["version"] == model.revision
    else:
        with pytest.raises(ValueError):
            response_features(req, raw_projection)
    evidence = write_json(tmp_path / "receipt.json", {"billed": True, "tokens": 23})
    review = write_json(tmp_path / "review.json", {
        "stage": "jev_request_recovery", "accepted": True, "reviewed_by": "test reviewer",
        "evidence": [{"path": str(evidence), "sha256": file_sha256(evidence)}],
        "request_key": job["request_key"], "expected_job_sha256": job["expected_job_sha256"],
        "dataset_id": "test", "action": "reconcile_billing", "release_saved_answer": True,
        "charged_usd": 23 * rate / 1e6, "input_tokens": 23, "retry_if_response_missing": False,
    })
    recovery.resolve(db_path, review, apply=True, writers_stopped=True)
    assert evaluate() == "recovered_response"
    assert evaluate() == "cache_hit"
    releases = {}
    counts = read_usage(db_path, "test", limits, releases=releases)
    reported = model.revision if case == "missing_versioned" else None
    assert releases == {(model.model, reported): 1}
    assert counts["attempts"] == len(sent) == counts["completed"] == 1
    assert counts["input_tokens"] == 23 and counts["held_usd"] == 0
    saved = cache.get(req, kind="verified_response")
    assert saved["provider_response"] == raw and saved["usage"] is None
    assert response_features(req, saved)["p_c001"] == .8
    if replay:
        # A2 must look up the paid variant, even though its payload is identical to the primary request.
        previous = digest(saved)
        trials.prepare_trials([(original, "original", previous)])
        response = trials.evaluate_trial(original, "original")
        verified, receipt = robustness.trial_evidence(trials, original, "original", response)
        assert verified.cache_key == req.cache_key != original.cache_key
        assert receipt["usage"] == {"input_tokens": 23} and receipt["model"] == model.model
        assert robustness.readout(verified, response, "original", studies={}) == pytest.approx([.1, .8, .1])
        assert digest(response) == previous
        with pytest.raises(ValueError):
            robustness.trial_evidence(trials, original, "meaning_swap", response)
    for tampered in (None, {}, dict(saved["decisionlift_usage_review"], request_key="wrong")):
        with pytest.raises(ValueError):
            response_features(req, dict(saved, decisionlift_usage_review=tampered))
    # A cached copy has no authority to clear the hold in a different ledger.
    foreign = ResponseCache(tmp_path / "foreign.sqlite3", "test")
    foreign.put(req, saved, kind="verified_response")
    with pytest.raises(ValueError, match="review"):
        DatasetExtractor(foreign, client, limits, validate_context=model.body_limit(8192)).evaluate(req)
    assert len(sent) == 1
    for changed in ({"model": "wrong"}, {"version": "wrong"}, {"answers": {}}, {"error": "failed"}):
        with pytest.raises(ValueError):
            response_features(req, dict(saved, provider_response={**raw, **changed}))
