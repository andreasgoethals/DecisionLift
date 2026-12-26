"""Native adapter contracts. These offline tests do not replace actual B200 evidence."""

import json
import types

import pytest

from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_yaml
from decisionlift.features import catalog
from decisionlift.features.questions.provider import probability_distribution, semantic_question
from decisionlift.models.decision.runtimes import frontier as native
from decisionlift.models.decision.runtimes.registry import source_module
from decisionlift.platform.vsc.setup_extractors import plan
from tests.test_glide import payload


@pytest.mark.parametrize("provider", native.MODELS)
def test_all_entry_points_require_separate_native_acceptance(provider):
    cfg = load_yaml("extractors")["candidates"][provider]
    assert (cfg["model"], cfg["revision"]) == native.MODELS[provider]
    assert catalog.PINS[provider] == cfg["revision"]
    assert provider in catalog.SELF_HOSTED and not cfg["enabled"]
    assert cfg["context_tokens"] == native.LIMIT
    assert load_yaml("0/self_hosted")["accepted_before_extraction_manifests"][provider].endswith(f"/before_extraction/accepted_{provider}.json")
    steps = {s["name"]: s for s in plan([provider])}
    assert provider + "_build" in steps[provider + "_tokens_prepare"]["dependencies"]
    assert provider + "_tokens" in steps[provider + "_scratch"]["dependencies"]
    assert provider + "_contracts" in steps[provider + "_pilot"]["dependencies"]
    assert steps[provider + "_contracts"]["cluster"] == "mindwell"
    assert "--cpus-per-task=14" in steps[provider + "_contracts"]["flags"]


def mammoth_counter():
    pytest.importorskip("pydantic", reason="Mammoth renderer dependency; also exercised in its native GPU contracts")
    root, _ = native.vendor_files()
    c = native.Counter.__new__(native.Counter)
    c.provider = "mammoth"
    native.package("test_mammoth", root / "qev")
    c.schema = source_module(root, "qev/schema.py", "test_mammoth.schema")
    c.renderer = source_module(root, "qev/prompt.py", "test_mammoth.prompt")
    c.tokenizer = types.SimpleNamespace(apply_chat_template=lambda messages, **kwargs: json.dumps(messages))
    return c


@pytest.mark.parametrize("kind", ["binary_probability", "choice", "ordered_choice"])
def test_native_mammoth_renderer_preserves_all_fields_and_options(kind):
    c = mammoth_counter()
    p = payload(kind)
    text, specials = c.render_parts(p)[0]
    assert specials is False
    messages = json.loads(text)
    question = semantic_question(p["question"])
    assert "Résumé 世界" in messages[1]["content"]
    assert question["instructions"] in messages[1]["content"]
    if kind == "choice":
        for meaning in question["criteria"].values():
            assert meaning in messages[1]["content"]
    if kind == "ordered_choice":
        assert messages[1]["content"].index("evidence -4") < messages[1]["content"].index("evidence 4")


def test_native_mammoth_rejects_empty_text_and_keeps_yes_first():
    c = mammoth_counter()
    p = payload()
    q = c.schema.SystemOneRequest(state=p["state"], questions={"q": semantic_question(p["question"])})
    assert c.renderer.render_question("q", q.questions["q"]).labels == ["yes", "no"]
    p["state"]["text"]["body"] = ""
    with pytest.raises(ValueError):
        c.render_parts(p)


def test_mammoth_rounding_is_provider_bound_not_a_general_normalization():
    values = [0.033333] * 30
    corrected, evidence = probability_distribution(values, "mammoth")
    assert sum(corrected) == pytest.approx(1, abs=1e-5)
    assert evidence["policy"] == "mammoth-six-decimal-simplex-v1"
    with pytest.raises(ValueError):
        probability_distribution([0.01] * 30, "mammoth")


def test_publisher_patch_and_source_are_hash_verified(tmp_path, monkeypatch):
    root, manifest = native.vendor_files()
    assert {"qev/engine.py", "qev/readout.py", "qev/prompt.py", "serve.patch"} <= manifest["files"].keys()
    assert "block_bidirectional" in (root / "qev/readout.py").read_text()
    assert "source/qev/readout.py" in native.asset_urls("mammoth")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    assert native.vendor_files() == (root, manifest)
    monkeypatch.setattr(native, "__file__", str(tmp_path / "frontier.py"))
    with pytest.raises(FileNotFoundError):
        native.vendor_files()


@pytest.mark.parametrize("provider", native.MODELS)
def test_runtime_rejects_multiple_questions_and_images_before_model_call(provider):
    runtime = native.Runtime.__new__(native.Runtime)
    runtime.provider = provider
    for request in ({"questions": {"a": {}, "b": {}}}, {"questions": {"a": {}}, "images": ["x"]}):
        with pytest.raises(ValueError):
            runtime.predict(request)


def test_only_drex_inference_carries_the_new_token_measurement_identity():
    assert native.INFERENCE_IDENTITIES["mammoth"] == native.IMPLEMENTATION_SHA256
    assert native.INFERENCE_IDENTITIES["drex_max"] != native.IMPLEMENTATION_SHA256


def test_drex_native_preparation_is_rechecked_and_never_truncated():
    r = native.Runtime.__new__(native.Runtime)
    r.provider = "drex_max"
    calls, hooks = [], []

    def register(hook):
        hooks.append(hook)
        return types.SimpleNamespace(remove=lambda: hooks.remove(hook))

    tokens = 123

    def predict(rows, **kwargs):
        calls.append((rows, kwargs))
        mask = types.SimpleNamespace(sum=lambda: types.SimpleNamespace(item=lambda: tokens))
        hooks[0](r.model, (types.SimpleNamespace(inputs={"attention_mask": mask}),))
        return [[0.2, 0.8]]

    r.model = types.SimpleNamespace(register_forward_pre_hook=register, predict=predict)
    r.decode = lambda q, p: {"type": "noul", "noul": p[1]}
    raw = r.predict({"state": {"body": "abc"}, "questions": {"semantic": {"type": "noul"}}})
    assert raw["answers"]["semantic"]["noul"] == 0.8
    assert raw["usage"]["input_tokens"] == 123
    assert len(calls) == 1 and calls[0][1] == {"max_length": 16385, "batch_size": 1}
    assert not hooks
    tokens = native.LIMIT + 1
    with pytest.raises(ValueError, match="exceeds the audited context"):
        r.predict({"state": {"body": "abc"}, "questions": {"semantic": {"type": "noul"}}})
    assert not hooks
    r.model.predict = lambda *args, **kwargs: [[0.2, 0.8]]
    with pytest.raises(ValueError, match="one native Drex forward"):
        r.predict({"state": {"body": "abc"}, "questions": {"semantic": {"type": "noul"}}})
    assert not hooks


def test_mapika_probability_and_expectation_have_different_precision(monkeypatch):
    from decisionlift.features.questions import provider
    from extensions.decision_models.mapika_2b import MODEL

    monkeypatch.setattr(provider, "_decision_model", lambda name: MODEL)
    values = [0.3333, 0.3333, 0.0, 0.3333] + [0.0] * 5
    corrected, evidence = probability_distribution(values, MODEL.name)
    assert sum(corrected) == pytest.approx(1.0)
    assert evidence["maximum_absolute_adjustment"] <= 0.00005
    assert provider.score_consistency(1.33, values, MODEL.name)["policy"] == MODEL.score_policy
    with pytest.raises(ValueError, match="inconsistent"):
        provider.score_consistency(1.34, values, MODEL.name)
    with pytest.raises(ValueError):
        probability_distribution([0.333, 0.333, 0.333], MODEL.name)


def test_expectation_can_be_rounded_independently_of_exact_probabilities(monkeypatch):
    from decisionlift.features.questions import provider

    monkeypatch.setattr(provider, "_decision_model", lambda name: types.SimpleNamespace(score_decimals=2))
    values = [1 / 3, 1 / 3, 0.0, 1 / 3] + [0.0] * 5
    assert provider.score_consistency(1.33, values, "fixture")["rounding_envelope_used"]
    with pytest.raises(ValueError, match="inconsistent"):
        provider.score_consistency(1.34, values, "fixture")


def test_clef_publisher_rounds_both_probabilities_and_expectation(monkeypatch):
    from decisionlift.features.questions import provider
    from extensions.decision_models.clef_2 import MODEL

    monkeypatch.setattr(provider, "_decision_model", lambda name: MODEL)
    values = [0.3333, 0.3333, 0.0, 0.3333] + [0.0] * 5
    corrected, evidence = probability_distribution(values, MODEL.name)
    assert sum(corrected) == pytest.approx(1.0)
    assert evidence["maximum_absolute_adjustment"] <= 0.00005
    assert provider.score_consistency(1.3333, values, MODEL.name)["policy"] == MODEL.score_policy
    with pytest.raises(ValueError, match="inconsistent"):
        provider.score_consistency(1.33, values, MODEL.name)
    with pytest.raises(ValueError):
        probability_distribution([0.333, 0.333, 0.333], MODEL.name)
