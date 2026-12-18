"""Byte-identity of every built-in decision model's request construction after removing name dispatch.

A recording fake runtime (tokenizer, renderer, engine, model) logs every argument the A2
interfaces hand to it: the native-input digest (`robustness.model_input`), the ordered-field
witness and forward call (`field_presentation.prepare`), the ordered-field batch rows
(`field_presentation.evaluate_in_batch`) and the offline call shapes (`alternatives.preview`).
`GOLDEN` holds the digest of each log computed with the name-keyed implementation at the base
commit (70127e1); the hook-based implementation must reproduce it exactly.
"""

import json
from copy import copy
from types import SimpleNamespace

import pandas as pd
import pytest

from decisionlift.core.utils.serialization import canonical_json, digest

PROVIDERS = ("jev", "liquid", "liquid_lfm3", "perplexity", "cloudflare", "intern", "strands", "h2o", "sii",
             "kev", "decision3", "nimble", "glide", "mammoth", "drex_max", "knowline", "sieve", "unregistered")


def _ids(value):
    return list((value if isinstance(value, str) else canonical_json(value)).encode())


class _Log(list):
    def add(self, *entry):
        self.append(json.loads(json.dumps(entry, default=repr)))
        return entry


class _Tokenizer:
    bos_token = "<s>"

    def __init__(self, log):
        self.log = log

    def __call__(self, text, **kwargs):
        self.log.add("tokenizer", text, kwargs)
        return {"input_ids": _ids(text) + ([1] if kwargs.get("add_special_tokens") else [])}

    def encode(self, text, **kwargs):
        self.log.add("encode", text, kwargs)
        return _ids(text)

    def apply_chat_template(self, messages, **kwargs):
        self.log.add("chat_template", messages, kwargs)
        return _ids([messages, kwargs]) if kwargs.get("tokenize") else canonical_json([messages, kwargs])


class _Renderer:
    def __init__(self, log):
        self.log = log
        self.table = {
            "encode_record": lambda tok, body, max_length: SimpleNamespace(
                input_ids=_ids(self.log.add("encode_record", body, max_length))),
            "compile_row": lambda row: SimpleNamespace(messages=[self.log.add("compile_row", row)]),
            "validate_request": lambda body: {"validated": body},
            "decision_messages": lambda row, codes: [self.log.add("decision_messages", row, codes)],
        }

    def __getitem__(self, key):
        return self.table[key]

    def render(self, tok, state, question, **kwargs):
        return canonical_json(self.log.add("render", state, question, kwargs))

    def prompt(self, tok, row, labels):
        return canonical_json(self.log.add("prompt", row, labels))

    def prepare_prompts(self, tok, state, schema, limit):
        self.log.add("prepare_prompts", state, schema, limit)
        return SimpleNamespace(full_ids=[_ids([state, schema])], candidate_ids=[[7, 8]])


class _Counter:
    limit = 10**9
    lead = "LEAD"
    codes = {"code": 1}
    labels = ["A", "B"]
    policy = {"orders": 2, "reads": 1, "reread_max": 3}

    def __init__(self, provider, log, prepared):
        self.provider, self.log = provider, log
        self.tokenizer, self.renderer = _Tokenizer(log), _Renderer(log)
        if prepared:
            self.prepare = lambda payload: {"ids": _ids(self.log.add("prepare", payload))}
        self.engine = SimpleNamespace(_render=lambda state, questions, flag: (
            None, {"semantic": [canonical_json(self.log.add("engine_render", state, questions, flag))]}, None))
        self.model_type = SimpleNamespace(
            encode=lambda renderer, state, questions: (
                "ST", self.log.add("arena_encode", state, questions)[1], [["o1", "o2", "o3", "o4"]], None),
            units=lambda renderer, st, ins, order, reads, reread: [(_ids(self.log.add("units", st, ins, order,
                                                                                         reads, reread)),)])

    def __call__(self, payload):
        return 5

    def _question(self, text):
        # Not logged: its text reaches the renderer log; unsupported runtimes rendered it before raising.
        return ({"instructions": "I:" + text}, ["k1", "k2"], ["d1", "d2"])

    def _prepare(self, payload):
        return {"ids": _ids(self.log.add("_prepare", payload)), "schema": "SCHEMA"}

    def render_parts(self, payload):
        return [(canonical_json(payload["state"]), False), ("Q" + canonical_json(payload["question"]), True)]


class _Model:
    def __init__(self, log):
        self.log = log
        self.hooks = []

    def register_forward_pre_hook(self, hook):
        self.hooks.append(hook)
        return SimpleNamespace(remove=lambda: self.hooks.remove(hook))

    def predict(self, *args, **kwargs):
        if self.hooks:
            # The pinned Perplexity runtime prepares its padded batch inside predict.
            # The mock deliberately counts five tokens per row, including the witness.
            import numpy as np

            rows = args[0]
            batch = self.prepare(rows)
            mask = np.ones((len(rows), batch.input_tokens // len(rows)), dtype=int)
            for hook in self.hooks:
                hook(self, (SimpleNamespace(inputs={"attention_mask": mask}),))
        self.log.add("predict", args, kwargs)
        rows = args[0] if args else []
        return [[0.5, 0.5] for _ in rows] if isinstance(rows, list) else {"usage": {}}

    def predict_many(self, rows):
        self.log.add("predict_many", rows)
        return [{"answers": {}, "usage": {"input_tokens": 5}} for _ in rows]

    def prepare(self, rows):
        self.log.add("model_prepare", rows)
        return SimpleNamespace(input_tokens=5 * len(rows))

    def system_one(self, **kwargs):
        return self.log.add("system_one", kwargs)

    def predict_payload(self, payload):
        return self.log.add("predict_payload", payload, self.counter.prepare(payload))


def _payloads():
    from decisionlift.core.metadata import extract_metadata
    from decisionlift.core.utils.config import load_config
    from decisionlift.features.questions.requests import build_requests

    out = []
    for task, targets in (("cls", [0, 1, 0]), ("cls", [0, 1, 2]), ("reg", [0.1, 2.0, 4.3])):
        frame = pd.DataFrame({"text": ["Example évidence", "More\ntext", "Third text"], "z": ["b", "", "c"],
                              "y": targets})
        meta = extract_metadata(frame, {"target": "y", "task_type": task}, dataset_id="fixture",
                                dataset_name="Fixture", text_columns=["text", "z"])
        out.extend(build_requests(frame.drop(columns="y"), meta, 0, load_config()))
    return out


def _attempt(log, label, call, *args):
    try:
        log.add(label, call(*args))
    except Exception as error:  # noqa: BLE001 - the error text is part of the recorded behaviour
        log.add(label, "error", type(error).__name__, str(error))


def request_log(provider):
    """Everything the A2 interfaces send to a fake `provider` runtime, for six label-free requests."""
    from decisionlift.evaluations.A import field_presentation as field
    from decisionlift.evaluations.A import robustness
    from decisionlift.features.extraction.alternatives import preview

    log = _Log()
    settings = {"model": "M", "version": "v", "request_configuration": {"batch_size": 8}}
    original = field.response_features
    field.response_features = lambda request, response: log.add("response_features", response)
    try:
        requests = _payloads()
        for request in requests:
            payload = json.loads(request.payload_json)
            _attempt(log, "preview", preview, request, provider)
            for prepared in (True, False):
                counter = _Counter(provider, log, prepared)
                _attempt(log, "model_input", robustness.model_input, counter, payload)
            counter = _Counter(provider, log, False)
            model = _Model(log)
            model.counter = copy(counter)
            client = SimpleNamespace(provider=provider, counter=counter, settings=settings, model=model,
                                     decode=lambda q, v: {"q": q, "v": v},
                                     torch=SimpleNamespace(inference_mode=lambda: _Null(),
                                                           cuda=SimpleNamespace(synchronize=lambda: None)))
            presentation = None
            try:
                presentation = field.prepare(client, payload)
                log.add("prepare", presentation.signature, presentation.input_tokens, presentation.batch_row)
                _attempt(log, "forward", presentation.predict)
            except Exception as error:  # noqa: BLE001
                log.add("prepare", "error", type(error).__name__, str(error))
            if presentation is not None:
                batch = [SimpleNamespace(payload_json=r.payload_json, settings_json=canonical_json(settings))
                         for r in requests[:3]]
                _attempt(log, "batch", field.evaluate_in_batch, client, batch, 1, presentation)
    finally:
        field.response_features = original
    return log


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


GOLDEN = {
    "jev": "e70dc063035c1cced15dd3dd37013aac218023bc5897f5e463559d5cd6e344a7",
    "liquid": "df53b76ec2f452042745ce19c73a1f3e62135ebfae190c13c6ee3ec0e992c650",
    "liquid_lfm3": "d3769b8eab009ffca5289c6cd3e751c1d290538450aafa86fad49821b630986d",
    "perplexity": "5da569af6b81df88746e25ef06c82e2a76a2a47b7587b73603270fad7bd4c157",
    "cloudflare": "26e50a0facff32bbb3854729c7c77e40451544508883f27ebe212571850cf514",
    "intern": "0446151674983533daad2fd82d52df636f54dcf1b1fe75c67f4d4b634f48dcef",
    "strands": "0bfe3e1cca576c283539dd13bb6194b590d175fc4c878bb3d792d5119de2d48a",
    "h2o": "d40abea0c82aa7afe37eb6dc46b3a2d236fe2f679cb49a17981f0655bb29de27",
    "sii": "933387cd915b47bffa19b1588d3b224f6146699902d2455a7ca38a82d69b1767",
    "kev": "597f94f3c4ba174d19d37286b9fe848a30931f67115d027fa03c25670ed7aa4e",
    "decision3": "2f4c7328ca068b32dcf9c2962c828875b84b03bb0ccbcdc3a60c2959a250af00",
    "nimble": "e5432bab9e30ea5587b67be603dde430273d9c55040fae29ef14731baf1e31dd",
    "glide": "3839aff4230650c800a2b58459f3a767ce82270b30486c57e5dd3eabaec524a2",
    "mammoth": "3d99d58c693a1d5d085ef22e7de43cb0d9e6ec16447df8d4a3075e7739de238a",
    "drex_max": "281c251b9184b3c4dbf57cf56ab7bf93efdbecb7caef7fd4e8fe96e6b131011a",
    "knowline": "7ba8f19807b7934b3dbd672458a414e5c3f920ab333bb2bcb9fc22366639d5a0",
    "sieve": "ec1884bc5df7cc9dc3046a5bcd26c9b36d64baf6b6f816f92fd1d7220cf3b0a7",
    "unregistered": "a83f6100dd23ba147af99d6fe8113807c1855a2a6398e8e7b142e879ebf99582",
}


@pytest.mark.parametrize("provider", PROVIDERS)
def test_request_construction_matches_the_name_keyed_implementation(provider):
    assert digest(request_log(provider)) == GOLDEN[provider]


if __name__ == "__main__":  # Regenerate from a tree: python tests/test_decision_request_regression.py
    print(json.dumps({p: digest(request_log(p)) for p in PROVIDERS}, indent=4))
