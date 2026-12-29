"""Elephant 9B, using Base Labs' text-only, single-question OneJev path.

Elephant and Mammoth publish the identical patch for the same OneJev commit.
Use the reviewed source with Elephant's own tokenizer, settings and weights.
"""
from functools import cached_property

from decisionlift.core.utils.serialization import digest
from decisionlift.features.questions.provider import QUESTION_ID
from decisionlift.models.decision.runtimes.frontier import vendor_files

from ._shared import Candidate, Prepared, module, read, tokenizer

REVISION = "81ce62f1597c91e46767d4d02d6ac2e18534fe94"
PATCH = "f234c125f1d38d82104b9e1f24e75bde51e4401928acfba2fbf5c59ef2fb46b8"
WEIGHTS = "682f02348dfe4617dd21bba2915c12e805de8cf16327a61e895a831ea681d0ba"
LIMIT = 32768


def _source():
    root, manifest = vendor_files()
    if manifest["revision"] != REVISION or manifest["files"]["serve.patch"] != PATCH:
        raise ValueError("Elephant requires the publisher's pinned serving patch")
    return root / "qev", manifest


def _api(name):
    return module(_source()[0], "_dl_elephant_qev", name)


def _check_settings(folder):
    layout = {"readout": "slot_lm", "head_dim": 256, "n_slots": 256}
    mask = {"full_attention": "block_bidirectional", "linear_attention": "causal"}
    config = read(folder, "config.json")
    if (config.get("model_type") != "qwen3_5" or read(folder, "readout.json") != layout
            or config.get("modeling_overrides") != {**layout, "attention": mask}):
        raise ValueError("Unexpected Elephant architecture, mask or readout")


class Elephant(Candidate):
    @cached_property
    def implementation(self):
        return digest([super().implementation, _source()[1]])

    def encoder(self, folder):
        _check_settings(folder)
        schema, prompt = _api("schema"), _api("prompt")
        tok = tokenizer(folder)

        def encode(request):
            validated = schema.SystemOneRequest(**request)
            if set(validated.questions) != {QUESTION_ID}:
                raise ValueError("Elephant expects one study question")
            rendered = prompt.render_question(QUESTION_ID, validated.questions[QUESTION_ID])
            messages = prompt.build_messages(validated.state, rendered.suffix)
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
            return Prepared.from_ids(tok.encode(text, add_special_tokens=False))

        return encode

    def runtime(self, weights, folder, torch):
        _check_settings(weights)
        schema = _api("schema")
        engine = _api("engine").DecisionEngine(str(weights), device="cuda:0", max_branch_tokens=LIMIT,
                                              max_request_tokens=LIMIT, fork_mode="sequential")
        if (engine.info.extra.get("attention") != "noncausal" or engine.info.extra.get("readout") != "slot_lm"
                or engine.template_kwargs != {"enable_thinking": False}):
            raise ValueError("Elephant runtime differs from its reviewed prompt or readout")

        def run(request):
            response, meta = engine.decide(schema.SystemOneRequest(**request))
            return {**response.model_dump(mode="json"), "native_metadata": meta}

        return run


MODEL = Elephant.pinned("elephant_1", LIMIT, probability_decimals=6, runtime_revision=REVISION,
                        runtime_patch_sha256=PATCH, weights_sha256=WEIGHTS)
