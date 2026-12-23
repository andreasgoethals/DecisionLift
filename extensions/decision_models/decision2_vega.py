"""Decision 2.0 Vega. The adapter and its separately pinned Qwen base are inseparable."""

from decisionlift.features.questions.provider import QUESTION_ID

from ._shared import Candidate, Prepared, module, tokenizer, verified_base


class Vega(Candidate):
    def encoder(self, folder):
        package = folder / "decision2"
        infer = module(package, "_decisionlift_vega", "_vendor.dev2model.infer")
        inputs = module(package, "_decisionlift_vega", "_vendor.dev2model.decision_model")
        tok = tokenizer(folder)

        def encode(request):
            row = infer.question_to_row({"id": "request", "state": request["state"]},
                                        QUESTION_ID, request["questions"][QUESTION_ID])
            return Prepared.from_ids(inputs.encode(row, tok, self.checkpoint_settings["context_tokens"])["ids"])

        return encode

    def runtime(self, weights, folder, torch):
        base = verified_base(self.checkpoint_settings)
        api = module(folder / "decision2", "_decisionlift_vega", "api")
        model = api.Decision2.from_pretrained(weights, device="cuda:0", base_path=base, share_context=False)
        return lambda request: model.system_one(**request)


MODEL = Vega.pinned("decision2_vega", 32768, share_context=False)
