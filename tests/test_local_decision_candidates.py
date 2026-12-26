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

    assert set(NAMES) == {
        "bison_1", "clef_2", "intern_decision_08b", "karpo_31b", "knowline_gen2", "mapika_2b",
        "metadecision_rain", "nemotron_decision_8b", "open_jev_27b", "starlord_27b",
        "strands_decider_31b", "torchcast_31b", "t_decision_27b",
        "rev_mini", "rev_midi", "decision1_lux", "decision2_vega",
    }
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
    for field in ({"usage": None}, {"answers": [QUESTION_ID]}, {"answers": {QUESTION_ID: None}}):
        fake.return_value = {**response, **field}
        with pytest.raises(ValueError):
            model.predict(client, payload, q)
    for bad in [True, -3, 0, None]:
        fake.return_value = dict(response, usage=dict(input_tokens=bad))
        with pytest.raises(ValueError, match="measured"):
            model.predict(client, payload, q)
    fake.return_value = dict(response, answers={"other": {}})
    with pytest.raises(ValueError, match="one answer"):
        model.predict(client, payload, q)


@pytest.mark.parametrize("bad", [True, -0.5, 2.5, "12", None])
def test_native_ids_are_not_coerced(bad):
    with pytest.raises(ValueError, match="native token"):
        api.Prepared.from_ids([bad])


@pytest.mark.parametrize("filename", ["stale.pyc", "__pycache__/cached.pyc", "chat_template.jinja", "added_tokens.json"])
def test_reject_unlisted_files_in_pinned_snapshot(monkeypatch, tmp_path, filename):
    monkeypatch.setattr(api, "_lock", lambda name: {})
    (tmp_path / filename).parent.mkdir(exist_ok=True)
    (tmp_path / filename).write_bytes(b"fixture")
    with pytest.raises(ValueError, match="unexpected file"):
        api._check(tmp_path, "fixture")


def test_measure_overflow_before_blocking_inference(monkeypatch):
    counter = object.__new__(api.Counter)
    counter.limit = counter.sequence_limit = 3
    counter.encode = lambda _: api.Prepared.from_ids([1, 2, 3, 4], [1])
    monkeypatch.setattr(api, "request_for", lambda x: x)
    assert counter.count_many([{}]) == [5]
    assert list(counter.audit_lengths([{}])) == [(5, 4)]
    with pytest.raises(ValueError, match="truncation"):
        counter({})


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


def test_rev_measures_every_option_and_restores_ordinal_keys():
    from extensions.decision_models._rev import _answer, _plan

    q = semantic_question(dict(QUESTIONS[2], text="Predict"))
    tokenizer = Mock()
    tokenizer.encode.side_effect = lambda text, **opts: SimpleNamespace(ids=[1, 2, int(text)])
    scorer = Mock()
    scorer.render_paths.return_value = [str(i) for i in range(9)]
    plan = _plan(scorer, tokenizer, {"state": "input", "questions": {QUESTION_ID: q}})
    assert plan.count == 27 and len(plan.sequences) == 9
    tokenizer.encode.assert_called_with("8", add_special_tokens=False)
    probs = {i: float(i == 6) for i in range(9)}
    raw = {"type": "score", "probabilities": probs, "score": 6.0}
    answer = _answer(q, raw)
    assert answer["legend"]["6"] == "2" and answer["confidence"] == 1
    assert answer["probabilities"]["6"] == 1 and set(answer["probabilities"]) == set("012345678")
    probs.pop(2)
    with pytest.raises(ValueError, match="indices"):
        _answer(q, raw)


@pytest.mark.parametrize("name", ["decision1_lux", "decision2_vega"])
def test_router_segment_ids_come_from_publisher_encoder(name, monkeypatch, tmp_path):
    module = importlib.import_module("extensions.decision_models." + name)
    native = Mock()
    monkeypatch.setattr(module, "module", lambda *args: native)
    monkeypatch.setattr(module, "tokenizer", lambda *args: object())
    runtime = native.QwenRuntime.return_value if name == "decision1_lux" else native
    runtime.encode.return_value = {"ids": [8, 2, 1, 7]}
    shape = module.MODEL.encoder(tmp_path)
    state = {"text": {"field": "Café"}}
    q = {"type": "noul", "instructions": "Criterion"}
    plan = shape({"state": state, "questions": {QUESTION_ID: q}})
    assert plan.sequences == ((8, 2, 1, 7),)
    if name == "decision1_lux":
        native.validate_request.assert_called_once_with(state, {QUESTION_ID: q})
        native.validate_question.assert_called_once_with(QUESTION_ID, q)
    else:
        native.question_to_row.assert_called_once_with({"id": "request", "state": state}, QUESTION_ID, q)
        assert runtime.encode.call_args.args[-1] == 32768

def test_count_actual_rev_encodings(monkeypatch):
    from extensions.decision_models import _rev

    native = Mock(truncation=None, padding=None)
    native.encode.return_value = SimpleNamespace(ids=[1, 2, 3])
    scorer = SimpleNamespace(tokenizer=native)

    def decide(state, q):
        for label in ("true", "false"):
            scorer.tokenizer.encode(label, add_special_tokens=False)
        return {"type": q["type"], "noul": 0.8}

    scorer.decide = decide
    monkeypatch.setattr(_rev.Rev, "_api", lambda *_: SimpleNamespace(RevScorer=lambda *args, **kw: scorer))
    run = plugin("rev_mini").runtime(None, None, None)
    for _ in range(2):
        result = run({"state": "test", "questions": {QUESTION_ID: {"type": "noul"}}})
        assert result["usage"]["input_tokens"] == 6
    assert native.encode.call_count == 4
    native.truncation = {}
    with pytest.raises(ValueError, match="truncation"):
        _rev._unclipped(native)


def test_publisher_manifest_and_precision():
    assert plugin("strands_decider_31b").probability_decimals == 4
    base = json.loads((ROOT / "_base.json").read_bytes())
    for name in ("open_jev_27b", "decision2_vega"):
        cfg = plugin(name).checkpoint_settings
        locked = base[cfg["base_model_revision"]]
        assert cfg["base_model"] == locked["model"]
        assert cfg["base_manifest"] == api.digest(locked)
        assert len([key for key in locked["sha256"] if key.endswith(".safetensors")]) == 18
        assert {"crc32.txt", "generation_config.json", "merges.txt", "preprocessor_config.json",
                "video_preprocessor_config.json", "vocab.json"} <= locked["sha256"].keys()


def test_bison_explicit_block_and_sliding_masks():
    import numpy as np

    from extensions.decision_models.bison_1 import MODEL, _masks

    assert MODEL.probability_decimals == 6

    fields = _masks(np.arange(5), 3, 2)
    assert np.array_equal(fields["full_attention"][0, 0],
                          [[1, 1, 1, 0, 0]] * 3 + [[1] * 5] * 2)
    assert np.array_equal(fields["sliding_attention"][0, 0],
                          np.eye(5) + np.eye(5, k=-1))


def test_rain_preserves_full_inputs_and_rejects_reduced_retry(monkeypatch):
    from extensions.decision_models import metadecision_rain as rain

    core = SimpleNamespace(apply_profile=lambda c: None, apply_budget_tier=lambda c: None)
    monkeypatch.setattr(rain, "_service", lambda *args: core)
    monkeypatch.setattr(rain, "read", lambda *args: {
        "limits": {}, "model": {"vllm_options": {}}, "routing": {}, "usage": {},
    })
    cfg = rain._config(None)
    assert cfg["limits"]["max_prompt_tokens"] == rain.MODEL.checkpoint_settings["context_tokens"]
    assert cfg["limits"]["physical_max_prompt_tokens"] + 3 == cfg["model"]["vllm_options"]["max_model_len"]
    assert cfg["routing"]["mode"] == "fast_only"
    reply = {"usage": {"questions": {"a": {"fast_oom_retry": True}}}}
    client = SimpleNamespace(close=SimpleNamespace(alive=True),
                             service=SimpleNamespace(answer=lambda req: reply))
    with pytest.raises(ValueError, match="full planned"):
        rain._Session.__call__(client, {"questions": {"a": {}}})


def test_bison_checks_vendored_revision(monkeypatch):
    from extensions.decision_models import bison_1

    monkeypatch.setattr(bison_1, "vendor_files", lambda: (None, {"revision": "another"}))
    with pytest.raises(ValueError, match="OneJev"):
        bison_1._vendor()


def test_base_snapshot_cannot_silently_change_tokenization(tmp_path, monkeypatch):
    import huggingface_hub

    from decisionlift.features.extraction import checkpoint_hashes

    cfg = plugin("open_jev_27b").checkpoint_settings
    files = json.loads((ROOT / "_base.json").read_bytes())[cfg["base_model_revision"]]["sha256"]
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *args, **kwargs: str(tmp_path))
    monkeypatch.setattr(checkpoint_hashes, "hashes", lambda _: files)
    assert api.verified_base(cfg) == tmp_path
    files["added_tokens.json"] = "a" * 64
    with pytest.raises(ValueError, match="modified base"):
        api.verified_base(cfg)


def test_bison_selects_the_publishers_block_mask(monkeypatch, tmp_path):
    from extensions.decision_models import bison_1

    attention = {"full_attention": "block_bidirectional", "sliding_attention": "causal"}
    settings = {"attention": attention, "readout": "slot_lm", "head_dim": 256, "n_slots": 256}
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"baseten_modeling_overrides": settings}))
    reader = Mock(OVERRIDES_KEY="modeling_overrides")
    reader.ReadoutConfig.load.return_value = SimpleNamespace(noncausal=True, readout="slot_lm", n_slots=256)
    monkeypatch.setattr(bison_1, "_api", lambda name: reader)
    bison_1._configure_readout(tmp_path)
    assert reader.OVERRIDES_KEY == "baseten_modeling_overrides"
    reader.ReadoutConfig.load.assert_called_once_with(tmp_path)
    reader.ReadoutConfig.load.return_value.noncausal = False
    with pytest.raises(ValueError, match="preserve"):
        bison_1._configure_readout(tmp_path)
    attention["sliding_attention"] = "block_bidirectional"
    config.write_text(json.dumps({"baseten_modeling_overrides": settings}))
    with pytest.raises(ValueError, match="overrides"):
        bison_1._configure_readout(tmp_path)
