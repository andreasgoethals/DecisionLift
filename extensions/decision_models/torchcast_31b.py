"""Torchcast Decision. Multi-pass elimination decisions depend on earlier model outputs."""

from decisionlift.features.questions.provider import QUESTION_ID

from ._shared import Candidate, Prepared, module, pair, tokenizer


class Torchcast(Candidate):
    def encoder(self, folder):
        path = folder / "torchcast_decision"
        prompt = module(path, "torchcast_decision", "prompt")
        schema = module(path, "torchcast_decision", "request")
        tok = tokenizer(folder)
        prompt.check_tokenizer(tok)

        def encode(request):
            q = request["questions"][QUESTION_ID]
            if q["type"] == "choice" and len(q["criteria"]) > schema.MAX_OPTIONS:
                raise ValueError("Adaptive option elimination has no offline token count")
            parsed = schema.parse(request["state"], q)
            # render_ids silently clips the state. Audit the uncut native encoding first.
            return Prepared.from_ids(prompt._fast_ids(tok, parsed))

        return encode

    def runtime(self, weights, folder, torch):
        api = module(folder / "torchcast_decision", "torchcast_decision", "model")
        model = api.TorchcastDecision(str(weights), device="cuda")
        return lambda request: pair(model.decide(**request))


MODEL = Torchcast.pinned("torchcast_31b", 16384)
