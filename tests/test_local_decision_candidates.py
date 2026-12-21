"""Protocol tests for the standalone extension. No staged models or HTTP requests required."""

import importlib
import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from decisionlift.core.interfaces import OpenWeightDecisionModel, check_decision_model
from decisionlift.features.questions.provider import QUESTION_ID, semantic_question
from extensions.decision_models import _shared as api

ROOT = Path(__file__).resolve().parents[1] / "extensions" / "decision_models"
NAMES = sorted(api._PINS)
QUESTIONS = [
    dict(kind="binary_probability"),
    dict(kind="choice", allowed_answers=["low", "medium", "high"]),
    dict(kind="ordered_choice", allowed_answers=[dict(score=i, meaning=str(i)) for i in range(-4, 5)]),
]


def plugin(name):
    return importlib.import_module("extensions.decision_models." + name).MODEL


def test_catalogue_is_optional_and_one_module_per_model():
    from decisionlift.core.registry import decision_models

    assert len(NAMES) == 13
    assert {f.stem for f in ROOT.glob("*.py") if not f.name.startswith("_")} == set(NAMES)
    assert not set(NAMES).intersection(decision_models())
    assert len({plugin(name).revision for name in NAMES}) == len(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_candidate_pins_and_offline_contract(name, monkeypatch, tmp_path):
    model = plugin(name)
    assert isinstance(model, OpenWeightDecisionModel)
    assert model.name == name
    assert check_decision_model(model)["inference_tested"] is False
    urls = model.asset_urls()
    assert set(urls) == api._PINS[name]["sha256"].keys()
    assert set(model.required_tokenizer_files) <= set(urls)
    for file, url in urls.items():
        assert not Path(file).is_absolute() and ".." not in Path(file).parts
        assert re.search(r"/[0-9a-f]{40}/", url)
        assert not file.endswith((".pt", ".bin", ".safetensors"))
    with pytest.raises(ValueError, match="missing or modified"):
        api.Counter(model, tmp_path)
    settings = model.checkpoint_settings
    counter = SimpleNamespace(provider=model.name, folder=tmp_path, identity={"implementation": model.implementation})
    with pytest.raises(ValueError, match="Incompatible"):
        model.load(tmp_path, counter, dict(settings, revision="a" * 40), None)

    fake = Mock()
    monkeypatch.setattr(api, "_check", lambda *args: None)
    monkeypatch.setattr(api, "file_sha256", lambda p: api._PINS[name]["sha256"][p.relative_to(tmp_path).as_posix()]
                        if p.is_relative_to(tmp_path) else "adapter")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(type(model), "runtime", lambda *args: fake)
    loaded = model.load(tmp_path, counter, settings, None)
    assert loaded.model is fake and loaded.settings["candidate_adapter"] == counter.identity["implementation"]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("question", QUESTIONS)
def test_same_preview_and_inference_request(name, question):
    model = plugin(name)
    payload = {"state": "Résumé €", "question": dict(question, text="Estimate the outcome")}
    q = semantic_question(payload["question"])
    preview = model.preview(SimpleNamespace(payload_json=json.dumps(payload)))
    assert not preview["live_verified"]
    response = {"answers": {QUESTION_ID: {"type": q["type"]}}, "usage": {"input_tokens": 13}}
    fake = Mock(return_value=response)
    client = SimpleNamespace(model=fake)
    assert model.predict(client, payload, q) == response
    fake.assert_called_once_with(preview["arguments"])
    with pytest.raises(ValueError, match="Question differs"):
        model.predict(client, payload, {"type": "different"})
    for bad in [True, -3, 0, None]:
        fake.return_value = dict(response, usage=dict(input_tokens=bad))
        with pytest.raises(ValueError, match="measured"):
            model.predict(client, payload, q)
    fake.return_value = dict(response, answers={"other": {}})
    with pytest.raises(ValueError, match="one answer"):
        model.predict(client, payload, q)


def test_native_count_limits_are_per_sequence_and_per_request():
    two = api.Prepared.from_ids([1, 2, 3], [1, 2, 4], shared_count=4)
    assert two.count == 4
    with pytest.raises(ValueError):
        api.Prepared.from_ids([1, 2, 3], shared_count=2)
    counter = SimpleNamespace(encode=lambda _: two, limit=4, sequence_limit=3)
    assert api.Counter.plan(counter, {}) == two
    counter.sequence_limit = 2
    with pytest.raises(ValueError, match="truncation"):
        api.Counter.plan(counter, {})
