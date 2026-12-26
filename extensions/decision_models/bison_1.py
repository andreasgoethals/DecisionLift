"""Bison 1 compatibility implementation using the repository's verified OneJev slot-LM code.

The Bison checkpoint publishes a readout and a wire contract. This is a local compatibility
port with explicit block masks. A local numerical check cannot certify the hosted alias. It never calls a hosted alias.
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


def _masks(positions, prefix, window):
    """Gemma full layers see their own block and all earlier blocks.

    Each layer with a sliding window remains strictly causal. Build the two
    masks directly, without depending on which HF helper a wrapper imports.
    """
    suffix = positions >= prefix
    full = suffix[:, None] | ~suffix[None, :]
    # Avoid an n x n integer distance matrix for long requests.
    causal = positions[:, None] >= positions[None, :]
    causal &= (positions[:, None] - window) < positions[None, :]
    return {"full_attention": full[None, None], "sliding_attention": causal[None, None]}


def _single_branch_engine(torch):
    api = _api("engine")
    layout = _api("readout").token_layout

    class SingleBranch(api.DecisionEngine):
        def _prefix_and_suffix_ids(self, state, rendered):
            if len(rendered) != 1:
                raise ValueError("Bison requires exactly one question")
            # Find the actual suffix in the full rendering. The source text
            # itself may contain the upstream template's boundary marker.
            suffix = rendered[0].suffix
            text = self._render_prompt(state, suffix)
            ids, cut, _ = layout(self.tokenizer, text, text.rindex(suffix), [])
            if not 0 < cut < len(ids):
                raise ValueError("Bison requires nonempty state and question blocks")
            return ids[:cut], [ids[cut:]]

        def _run_sequential(self, state, rendered):
            # One semantic question per DecisionLift request. There is no
            # second branch that could benefit from retaining a KV cache.
            if len(rendered) != 1 or self.readout.head is not None:
                raise ValueError("Bison requires a single slot-LM question")
            question = rendered[0]
            prefix, (tail,) = self._prefix_and_suffix_ids(state, rendered)
            ids = torch.tensor([prefix + tail], device=self.device)
            window = self.model.config.get_text_config().sliding_window
            masks = _masks(torch.arange(ids.size(1), device=self.device), len(prefix), window)
            with torch.inference_mode():
                out = self.model(input_ids=ids, attention_mask=masks, use_cache=False,
                                 return_dict=True, logits_to_keep=1)
                logits, mass = self._readout(out.logits[0, -1], question.n_slots)
            return [api.BranchResult(question.qid, question.kind, question.labels,
                                     question.descriptions, logits, mass, len(tail))]

    return SingleBranch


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
        model = _single_branch_engine(torch)(str(weights), device="cuda:0", max_branch_tokens=32768,
                                             max_request_tokens=32768, fork_mode="sequential")
        model.template_kwargs = {"enable_thinking": False}
        if model.model.config.get_text_config()._attn_implementation != "sdpa":
            raise ValueError("Bison boolean masks require scaled dot-product attention")
        if model.info.extra["attention"] != "noncausal" or model.info.extra["readout"] != "slot_lm":
            raise ValueError("Unexpected Bison readout or mask")
        schema = _api("schema")

        def run(request):
            response, meta = model.decide(schema.SystemOneRequest(**request))
            return {**response.model_dump(mode="json"), "native_metadata": meta}

        return run


MODEL = Bison.pinned("bison_1", 32768, probability_decimals=6, implementation="single-branch-block-mask-v3",
                     runtime_revision=REVISION)
