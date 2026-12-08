"""Native ordered-state interfaces of the open runtimes (A2 field-order intervention).

Moved unchanged from `evaluations.A.field_presentation`, where each branch was keyed by the
provider name; each decision-model family now calls the function of its own runtime through
`DecisionModel.present_fields` / `present_fields_in_batch` / `native_input`.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass
from functools import partial

from decisionlift.core.utils.serialization import canonical_json, digest
from decisionlift.features.questions.provider import QUESTION_ID, semantic_question
from decisionlift.features.questions.requests import require_nonempty_text


@dataclass
class Presentation:
    signature: str
    input_tokens: int
    predict: Callable[[], dict]
    batch_row: dict | None = None

    def evaluate(self, client):
        if self.input_tokens > client.counter.limit:
            raise ValueError("Field presentation exceeds the native context limit")
        with client.torch.inference_mode():
            raw = self.predict()
        client.torch.cuda.synchronize()
        if raw["usage"]["input_tokens"] != self.input_tokens:
            raise ValueError("Field presentation token count differs from inference")
        return dict(provider=client.provider, model=client.settings["model"],
                    version=client.settings["version"], settings_sha256=digest(client.settings),
                    answers=raw["answers"], usage=raw["usage"], publisher_response=raw)


def _ordered_state(payload):
    return json.dumps(payload["state"], ensure_ascii=False, separators=(",", ":"), allow_nan=False)


# -- extended publisher renderers (h2o, sii, kev, decision3, nimble) ----------------------------
def _extended_input(counter, payload):
    # The production memoization key sorts the fields. Its native renderer below the
    # cache preserves order for H2O, Decision3 and Kev. SII and Nimble accept raw JSON.
    data = counter._prepare(payload)
    state = json.dumps(payload["state"], ensure_ascii=False, allow_nan=False)
    if counter.provider == "sii":
        q, keys, descriptions = counter._question(json.dumps(semantic_question(payload["question"]), ensure_ascii=False))
        row = dict(state=state, question=q["instructions"],
                   options=[dict(key=k, desc=d) for k, d in zip(keys, descriptions, strict=True)])
        text = counter.renderer.prompt(counter.tokenizer, row, counter.labels)
        data["ids"] = counter.tokenizer.encode(text, add_special_tokens=False)
    elif counter.provider == "nimble":
        native = counter.renderer.prepare_prompts(counter.tokenizer, state, data["schema"], sys.maxsize)
        data.update(ids=native.full_ids[0], candidate_ids=native.candidate_ids[0])
    return data


def _extended_predict(client, payload, prepared):
    # A shallow runtime view shares every weight and the released readout. Only
    # its input source differs: use the already witnessed token sequence for this call.
    runtime = copy(client.model)
    runtime.counter = copy(client.counter)
    runtime.counter.prepare = lambda _: prepared
    return runtime.predict_payload(payload)


def extended(client, payload):
    require_nonempty_text(payload)
    data = _extended_input(client.counter, payload)
    return Presentation(digest(data["ids"]), len(data["ids"]), partial(_extended_predict, client, payload, data))


# -- Cloudflare Clef joint-schema records ----------------------------------------------------
def clef(client, payload):
    require_nonempty_text(payload)
    counter = client.counter
    questions = {QUESTION_ID: semantic_question(payload["question"])}
    body = {"state": _ordered_state(payload), "questions": questions}
    encoded = counter.renderer["encode_record"](counter.tokenizer, body, max_length=sys.maxsize)
    ids = list(encoded.input_ids)
    return Presentation(digest(ids), len(ids), partial(client.model.predict, body), batch_row=body)


def clef_batch(client, payloads, questions, position, presentation):
    rows = [{"state": p["state"], "questions": {QUESTION_ID: q}} for p, q in zip(payloads, questions, strict=True)]
    rows[position] = presentation.batch_row
    return client.model.predict_many(rows)


def clef_input(counter, payload):
    body = {"state": payload["state"], "questions": {QUESTION_ID: semantic_question(payload["question"])}}
    encoded = counter.renderer["encode_record"](counter.tokenizer, body, max_length=sys.maxsize)
    return digest(list(encoded.input_ids))


def intern_input(counter, payload):
    body = {"state": payload["state"], "questions": {QUESTION_ID: semantic_question(payload["question"])}}
    compiled = counter.renderer["compile_row"](counter.renderer["validate_request"](body))
    ids = counter.tokenizer.apply_chat_template(
        compiled.messages,
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
        add_vision_id=True,
        return_dict=False,
    )
    return digest(list(ids))


# -- Liquid native renderer --------------------------------------------------------------------
def liquid(client, payload, *, mean_readout=False):
    require_nonempty_text(payload)
    counter = client.counter
    state = _ordered_state(payload)
    q = semantic_question(payload["question"])
    questions = {QUESTION_ID: q}
    tokenizer = counter.tokenizer
    rendered_question = counter._question(canonical_json(q))
    render_options = {"lead": counter.lead} if mean_readout else {}
    prompt = counter.renderer.render(tokenizer, state, rendered_question,
                                     bos=tokenizer.bos_token or "", **render_options)
    options = {"score_readout": "mean"} if mean_readout else {}
    predict = partial(client.model.system_one, state=state, questions=questions, **options)
    ids = tokenizer(prompt, add_special_tokens=False, truncation=False)["input_ids"]
    return Presentation(digest([ids]), len(ids), predict)


# -- Perplexity autojev chat template ----------------------------------------------------------
def _perplexity_predict(client, row):
    count = client.model.prepare([row]).input_tokens
    probabilities = client.model.predict([row], batch_size=1)[0]
    return dict(answers={QUESTION_ID: client.decode(row["question"], probabilities)},
                usage=dict(input_tokens=count, output_tokens=0), raw_probabilities=probabilities)


def perplexity(client, payload):
    require_nonempty_text(payload)
    counter = client.counter
    state = _ordered_state(payload)
    q = semantic_question(payload["question"])
    tokenizer = counter.tokenizer
    rendered_question = counter._question(canonical_json(q))
    messages = counter.renderer["decision_messages"](
        {"state": state, "question": rendered_question}, counter.codes)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    row = {"state": state, "question": q}
    ids = tokenizer(prompt, add_special_tokens=True, truncation=False)["input_ids"]
    return Presentation(digest([ids]), len(ids), partial(_perplexity_predict, client, row), batch_row=row)


def perplexity_batch(client, payloads, questions, counts, position, presentation):
    rows = [{"state": canonical_json(p["state"]), "question": q} for p, q in zip(payloads, questions, strict=True)]
    rows[position] = presentation.batch_row
    if client.model.prepare(rows).input_tokens != sum(counts):
        raise ValueError("Ordered-field batch token count differs from the native input")
    vectors = client.model.predict(rows, batch_size=len(rows))
    return [dict(answers={QUESTION_ID: client.decode(q, v)}, usage=dict(input_tokens=n, output_tokens=0),
                 raw_probabilities=v) for q, n, v in zip(questions, counts, vectors, strict=True)]


# -- Arena (KnowLine, Sieve) native units --------------------------------------------------------
def arena_inputs(counter, payload, *, engine_render=False):
    require_nonempty_text(payload)
    state, q = payload["state"], semantic_question(payload["question"])
    questions = {QUESTION_ID: q}
    if engine_render:
        _, prompts, _ = counter.engine._render(state, questions, False)
        return [counter.tokenizer.encode(prompts[QUESTION_ID][0], add_special_tokens=False)]
    st, ins, opts, _ = counter.model_type.encode(counter.renderer, state, questions)
    inputs = []
    orders = [opts]
    if counter.policy["orders"] == 2 and q["type"] == "choice" and q.get("permute") is not False:
        n = len(opts[0]) // 2
        orders.append([opts[0][n:] + opts[0][:n]])
    for order in orders:
        units = counter.model_type.units(counter.renderer, st, ins, order,
                                         counter.policy["reads"], counter.policy["reread_max"])
        inputs.extend(u[0] for u in units)
    return inputs
