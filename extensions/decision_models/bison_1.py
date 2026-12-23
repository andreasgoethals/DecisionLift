"""Bison 1 compatibility implementation using the repository's verified OneJev slot-LM code.

The Bison checkpoint publishes a readout and a wire contract. This is a local compatibility
port, pending a numerical comparison with the publisher. It never calls a hosted alias.
"""

from functools import cached_property

from decisionlift.core.utils.serialization import digest
from decisionlift.features.questions.provider import QUESTION_ID
from decisionlift.models.decision.runtimes.frontier import vendor_files

from ._shared import Candidate, Prepared, module, read, tokenizer

REVISION = "81ce62f1597c91e46767d4d02d6ac2e18534fe94"


def _vendor():
    source, manifest = vendor_files()
    if manifest["revision"] != REVISION:
        raise ValueError("Bison requires the reviewed OneJev revision")
    return source, manifest


def _api(name):
    source, _ = _vendor()
    return module(source / "qev", "_dl_bison_qev", name)


def _configure_readout(folder):
    # Base Labs stores its overrides under a publisher-specific key. Without
    # this mapping the upstream reader silently falls back to causal attention.
    key = "baseten_modeling_overrides"
    config = read(folder, "config.json")
    mask = {"full_attention": "block_bidirectional", "sliding_attention": "causal"}
    if ("modeling_overrides" in config or config.get(key) != {
            "attention": mask, "readout": "slot_lm", "head_dim": 256, "n_slots": 256}):
        raise ValueError("Unexpected Bison modeling overrides")
    # Only the private _dl_bison_qev namespace sees this publisher's config key.
    readout = _api("readout")
    readout.OVERRIDES_KEY = key
    parsed = readout.ReadoutConfig.load(folder)
    if not parsed.noncausal or parsed.readout != "slot_lm" or parsed.n_slots != 256:
        raise ValueError("Bison readout did not preserve the publisher's mask")


class Bison(Candidate):
    @cached_property
    def implementation(self):
        return digest([super().implementation, _vendor()[1]])

    def encoder(self, folder):
        if read(folder, "readout.json") != {"readout": "slot_lm", "n_slots": 256, "head_dim": 256}:
            raise ValueError("Bison readout differs from the compatibility port")
        schema, prompt = _api("schema"), _api("prompt")
        tok = tokenizer(folder)

        def encode(request):
            q = schema.SystemOneRequest(**request).questions[QUESTION_ID]
            suffix = prompt.render_question(QUESTION_ID, q).suffix
            messages = prompt.build_messages(request["state"], suffix)
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
            return Prepared.from_ids(tok.encode(text, add_special_tokens=False))

        return encode

    def runtime(self, weights, folder, torch):
        _configure_readout(weights)
        model = _api("engine").DecisionEngine(str(weights), device="cuda:0", max_branch_tokens=131072,
                                              max_request_tokens=131072, fork_mode="sequential")
        if model.info.extra["attention"] != "noncausal" or model.info.extra["readout"] != "slot_lm":
            raise ValueError("Unexpected Bison readout or mask")
        schema = _api("schema")

        def run(request):
            response, meta = model.decide(schema.SystemOneRequest(**request))
            return {**response.model_dump(mode="json"), "native_metadata": meta}

        return run


MODEL = Bison.pinned("bison_1", 131072, implementation="onejev-slot-lm-compatibility",
                     runtime_revision=REVISION)
