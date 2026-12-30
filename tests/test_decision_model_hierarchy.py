"""The decision-model class hierarchy, registration validation and API credential resolution."""

from __future__ import annotations

import json
import textwrap
import warnings

import pytest

from decisionlift.core import interfaces, registry
from decisionlift.core.interfaces import (
    CredentialSpec,
    DecisionModel,
    HostedBackend,
    HostedDecisionModel,
    OpenWeightDecisionModel,
)
from decisionlift.models.decision.hosted import key_resolution as credentials


def test_every_built_in_model_is_on_the_right_branch_and_access_is_derived():
    from decisionlift.cli import listing

    models = registry.decision_models()
    for name, model in models.items():
        assert isinstance(model, DecisionModel)
        expected = HostedDecisionModel if name == "jev" else OpenWeightDecisionModel
        assert isinstance(model, expected), name
        assert model.access == expected.access
        assert "access" not in vars(model) and "kind" not in vars(model)
    api = set(registry.select("decision", access="api"))
    assert api == {n for n, m in models.items() if isinstance(m, HostedDecisionModel)} == {"jev"}
    assert set(registry.decision_models("open_weight")) == set(models) - api
    rows = {r["name"]: r for r in listing("decision")}
    assert {n for n, r in rows.items() if r["route"] == "API"} == api
    assert all("kind" not in r and "version" not in r for r in rows.values())


def test_revision_is_the_one_identity_field_and_version_kind_are_deprecated_aliases():
    model = registry.decision_model("liquid")
    assert model.revision == "051bcc464b01b9f92942b364d9586b0ef5912432"
    with pytest.warns(DeprecationWarning, match="revision"):
        assert model.version == model.revision
    with pytest.warns(DeprecationWarning, match="access"):
        assert model.kind == "open_weight"
    with pytest.raises(AttributeError):
        model.version = "x"  # read-only alias
    assert registry.component_revision(model) == model.revision
    from dataclasses import replace

    with pytest.warns(DeprecationWarning, match="revision="):
        moved = replace(model, name="liquid_copy", version="1" * 40)
    assert moved.revision == "1" * 40


def test_open_weight_defaults_are_generic_and_hosted_has_no_gpu():
    assert OpenWeightDecisionModel.resources.gpu == "cuda"
    assert HostedDecisionModel.resources.gpu is None
    for model in registry.decision_models("open_weight").values():
        assert model.resources.gpu == "cuda"


class _Hosted(HostedDecisionModel):
    name, model, revision = "h", "h/1", "2026-01-01"


class _Open(OpenWeightDecisionModel):
    name, model = "o", "o/1"

    def predict(self, client, payload, question):
        return {}


def test_registration_validation_names_the_problem():
    assert any("needs a backend" in p for p in interfaces.decision_problems(_Hosted()))
    no_decoder = type("NoDecoder", (_Hosted,), {"backend": HostedBackend("h", object, lambda a: 0)})()
    assert any("decode_response" in p for p in interfaces.decision_problems(no_decoder))
    ok = type("Ok", (_Hosted,), {"backend": HostedBackend("h", object, lambda a: 0,
                                                          decode_response=interfaces.native_response)})()
    assert not interfaces.decision_problems(ok)
    unpinned = type("Unpinned", (_Open,), {"revision": ""})()
    assert any("checkpoint pin" in p for p in interfaces.decision_problems(unpinned))
    assert not interfaces.decision_problems(type("Pinned", (_Open,), {"revision": "a" * 40})())


def test_offline_adapter_check_distinguishes_catalogue_from_execution():
    from decisionlift.api import check_decision_model

    for model in registry.decision_models().values():
        report = check_decision_model(model)
        assert report["name"] == model.name and report["inference_tested"] is False

    class Incomplete(_Open):
        revision = "a" * 40
        resources = interfaces.Resources(max_batch=2)

        def load(self, folder):
            raise AssertionError("The offline check must never load a model")

    with pytest.raises(ValueError, match=r"implement counter.*load must accept 4.*implement predict_many"):
        check_decision_model(Incomplete())


def test_adapter_settings_cannot_replace_the_checkpoint_or_counter():
    from decisionlift.features.extraction.self_hosted import _runtime_settings

    pinned = {"checkpoint_sha256": "a", "counter_id": "b"}
    for key in pinned:
        with pytest.raises(ValueError, match=key):
            _runtime_settings(pinned, interfaces.Loaded(None, {key: "changed"}))
    added = _runtime_settings(pinned, interfaces.Loaded(None, {"readout": "native"}))
    assert added == {**pinned, "readout": "native"} and "readout" not in pinned


def test_registry_refuses_an_invalid_plugin_with_its_origin(tmp_path):
    folder = tmp_path / "bad"
    folder.mkdir()
    (folder / "bad_api.py").write_text(textwrap.dedent('''
        from decisionlift.api import HostedDecisionModel

        class Bad(HostedDecisionModel):
            name, model, revision = "bad_api", "bad/1", "r1"

        MODEL = Bad()
    '''), encoding="utf-8")
    registry.include(folder)
    try:
        with pytest.raises(ValueError, match=r"include path .*bad_api.*needs a backend"):
            registry.decision_models()
    finally:
        registry._INCLUDE.remove(folder.resolve())
        registry.refresh()


def test_legacy_access_only_plugin_is_adapted_with_a_deprecation_warning():
    class Legacy:
        name, model, version, access, provider, order = "legacy", "x/y", "0" * 40, "open_weight", "T", 5
        training = "zero_shot"

        def predict(self, client, payload, question):
            return {"ok": True}

    with pytest.warns(DeprecationWarning, match="OpenWeightDecisionModel"):
        adapted = interfaces.as_decision_model(Legacy(), origin="test")
    assert isinstance(adapted, OpenWeightDecisionModel) and adapted.access == "open_weight"
    assert adapted.revision == "0" * 40 and adapted.order == 5 and adapted.predict(None, {}, {}) == {"ok": True}
    assert not adapted.presents_fields and adapted.probability_policy == interfaces.DEFAULT_PROBABILITY_POLICY
    with pytest.raises(ValueError, match="must subclass"):
        interfaces.as_decision_model(type("Nothing", (), {"name": "n"})())


def test_removed_aliases_are_gone():
    import decisionlift.models.embedders._spec as embedders

    assert not hasattr(interfaces, "Encoder")
    assert not hasattr(embedders, "EncoderPlugin")
    assert not hasattr(registry, "native_system")


def test_hidden_states_can_be_declared_by_an_embedder():
    from decisionlift.core.capabilities import CAPABILITIES, HiddenStates, validate

    assert "embedder" in CAPABILITIES["hidden_states"]

    class Wrapper:
        name, access, training, dimension = "c1", "open_weight", "zero_shot", 8
        capabilities = frozenset({"hidden_states"})
        hidden_states = HiddenStates(layers="last", token="last", pooling="mean", dimension=8)
        base = "liquid"

    assert not validate(Wrapper(), "embedder")


# -- credentials ---------------------------------------------------------------------------
SPEC = CredentialSpec(provider="acme", env_var="ACME_KEY", local_file="secrets/acme.local.json")


@pytest.fixture
def clean(monkeypatch, tmp_path):
    for name in ("ACME_KEY", "DECISIONLIFT_ACME_API_KEY", "DECISIONLIFT_SECRETS_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(credentials.paths, "on_cluster", lambda: False)
    return tmp_path


def test_resolution_order(clean, monkeypatch):
    local = clean / "acme.local.json"
    local.write_text(json.dumps({"api_key": "from-local"}), encoding="utf-8")
    assert credentials.resolve_api_key(SPEC, local_path=local) == "from-local"
    secrets = clean / "user-secrets.json"
    secrets.write_text(json.dumps({"acme": {"api_key": "from-secrets"}}), encoding="utf-8")
    monkeypatch.setenv("DECISIONLIFT_SECRETS_FILE", str(secrets))
    assert credentials.resolve_api_key(SPEC, local_path=local) == "from-secrets"
    monkeypatch.setenv("DECISIONLIFT_ACME_API_KEY", "from-standard")
    assert credentials.resolve_api_key(SPEC, local_path=local) == "from-standard"
    monkeypatch.setenv("ACME_KEY", "from-provider-env")
    assert credentials.resolve_api_key(SPEC, local_path=local) == "from-provider-env"
    assert credentials.source(SPEC, local_path=local) == "ACME_KEY"
    assert credentials.resolve_api_key(SPEC, api_key=" explicit ", local_path=local) == "explicit"


def test_status_and_dispatch_reject_the_same_bad_source(clean, monkeypatch):
    monkeypatch.setenv("ACME_KEY", "bad key")
    monkeypatch.setenv("DECISIONLIFT_ACME_API_KEY", "fallback")
    assert credentials.present(SPEC)
    for inspect in (credentials.source, credentials.resolve_api_key):
        with pytest.raises(credentials.CredentialFormatError, match="whitespace") as error:
            inspect(SPEC)
        assert "bad key" not in str(error.value)


def test_jev_keeps_typesafe_precedence(clean, monkeypatch):
    from decisionlift.features.extraction import auth

    monkeypatch.setenv("DECISIONLIFT_JEV_API_KEY", "standard-jev")
    assert auth.api_key() == "standard-jev"
    monkeypatch.setenv("TYPESAFE_API_KEY", "typesafe-jev")
    assert auth.api_key() == "typesafe-jev"
    assert registry.decision_model("jev").credentials == auth.JEV_CREDENTIALS


def test_missing_key_explains_every_option_and_never_leaks(clean, monkeypatch):
    with pytest.raises(credentials.CredentialMissingError) as caught:
        credentials.resolve_api_key(SPEC, local_path=clean / "absent.json")
    text = str(caught.value)
    for option in ("ACME_KEY", "DECISIONLIFT_ACME_API_KEY", "DECISIONLIFT_SECRETS_FILE", "secrets/acme.local.json"):
        assert option in text
    monkeypatch.setenv("ACME_KEY", "bad secret-value")
    with pytest.raises(credentials.CredentialFormatError) as caught:
        credentials.resolve_api_key(SPEC)
    assert "secret-value" not in str(caught.value)
    assert credentials.redact("token=abc123 again abc123", "abc123") == "token=<redacted> again <redacted>"


def test_local_file_is_never_read_on_the_cluster(clean, monkeypatch):
    local = clean / "acme.local.json"
    local.write_text(json.dumps({"api_key": "laptop-only"}), encoding="utf-8")
    monkeypatch.setattr(credentials.paths, "on_cluster", lambda: True)
    assert not credentials.present(SPEC, local_path=local)
    with pytest.raises(credentials.CredentialMissingError):
        credentials.resolve_api_key(SPEC, local_path=local)


def test_keys_never_enter_request_identities(clean, monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = registry.decision_model("jev")
    assert "api_key" not in json.dumps(model.checkpoint_settings)
    assert all(not isinstance(v, str) or "KEY" not in v for v in vars(model.credentials).values()
               if v != model.credentials.env_var)


def test_config_pins_equal_the_plugin_pins():
    """The evaluation identity hashes config/extractors.yaml; runtimes read the plug-in file."""
    from decisionlift.core.utils.config import load_yaml

    candidates = load_yaml("extractors")["candidates"]
    models = registry.discover("decision")
    assert set(candidates) == {n for n, m in models.items() if getattr(m, "checkpoint_settings", None)}
    for name, block in candidates.items():
        assert dict(models[name].checkpoint_settings) == {k: v for k, v in block.items() if k != "enabled"}, name
        assert registry.checkpoint_pins(name) == dict(models[name].checkpoint_settings)
        if models[name].access == "open_weight":
            assert (block["model"], block["revision"]) == (models[name].model, models[name].revision)


def test_contributing_examples_register_as_their_access_route(tmp_path):
    """The two one-file examples in CONTRIBUTING.md are valid plug-ins (no runtime imported)."""
    import re
    from pathlib import Path
    from types import SimpleNamespace

    from decisionlift.cli import listing

    text = (Path(__file__).resolve().parents[1] / "CONTRIBUTING.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    assert len(blocks) == 2
    for block in blocks:
        name = re.search(r"\(my_plugins/(\w+)\.py\)", block).group(1)
        (tmp_path / f"{name}.py").write_text(block, encoding="utf-8")
    previous = registry._INCLUDE.copy()
    registry.include(tmp_path)
    try:
        registry.refresh()
        api, open_weight = registry.decision_model("acme_api"), registry.decision_model("example_decider")
        assert isinstance(api, HostedDecisionModel) and isinstance(open_weight, OpenWeightDecisionModel)
        routes = {r["name"]: r["route"] for r in listing("decision")}
        assert (routes["acme_api"], routes["example_decider"]) == ("API", "open weights")
        assert registry.discover("hosted")["acme_api"] is api.backend
        assert api.backend.campaign([]) == 0
        with pytest.raises(NotImplementedError, match="reviewed campaign"):
            api.backend.campaign(["--execute"])
        request = SimpleNamespace(settings_json=json.dumps({"model": api.model, "version": api.revision}))
        reply = {"model": api.model, "version": api.revision, "answer": {}, "usage": {}}
        assert api.backend.decode_response(request, reply)["version"] == api.revision
        for change in ({"version": "unreviewed"}, {"version": None}, {"model": "unreviewed"}):
            with pytest.raises(ValueError, match="provider release"):
                api.backend.decode_response(request, {**reply, **change})
        assert registry.checkpoint_pins("example_decider")["context_tokens"] == 8192
    finally:
        registry._INCLUDE[:] = previous
        registry.refresh()


def test_a2_built_in_interventions_are_ordinary_plugins():
    from decisionlift.evaluations.A import robustness

    found = registry.discover("interventions")
    assert {"wording", "field_order", "option_order", "meaning_swap"} <= set(found)
    assert all(registry._ORIGINS[("interventions", n)].startswith("built in") for n in
               ("wording", "field_order", "option_order", "meaning_swap"))
    payload = {"state": {"text": {"a": "1", "b": "2"}},
               "question": {"kind": "choice", "text": "Q?", "allowed_answers": ["x", "y", "z"]}}
    wording = {"original": "Q?", "paraphrase_1": "Asked otherwise?"}
    assert list(robustness.intervene(payload, "field_order", wording)["state"]["text"]) == ["b", "a"]
    assert robustness.intervene(payload, "option_order", wording)["question"]["allowed_answers"] == ["z", "y", "x"]
    assert robustness.intervene(payload, "paraphrase_1", wording)["question"]["text"] == "Asked otherwise?"
    assert payload["question"]["allowed_answers"] == ["x", "y", "z"]  # The original is never mutated.
    assert found["option_order"].align([0.1, 0.2, 0.7]) == [0.7, 0.2, 0.1]
    assert found["meaning_swap"].align([0.25, 0.75]) == [0.75, 0.25]


def test_option_order_alignment_neither_mutates_nor_requires_a_list():
    import numpy as np

    found = registry.discover("interventions")
    original = [0.1, 0.2, 0.7]
    assert found["option_order"].align(original) == [0.7, 0.2, 0.1]
    assert original == [0.1, 0.2, 0.7]
    assert found["option_order"].align((0.1, 0.9)) == [0.9, 0.1]
    assert found["option_order"].align(np.array([0.1, 0.2, 0.7])) == [0.7, 0.2, 0.1]
