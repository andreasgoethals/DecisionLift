"""Intern-Decision 0.8B. Use the same non-thinking chat template as HFBackend."""

from ._shared import Candidate, Prepared, module, tokenizer


class InternSmall(Candidate):
    def encoder(self, folder):
        api = module(folder, "_dl_intern_small", "inference")
        tok = tokenizer(folder)

        def encode(request):
            messages = api.compile_row(api.validate_request(request)).messages
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False,
                                           enable_thinking=False, add_vision_id=True)
            return Prepared.from_ids(tok(text, add_special_tokens=False)["input_ids"])

        return encode

    def runtime(self, weights, folder, torch):
        api = module(folder, "_dl_intern_small", "inference")
        return api.DecisionEngine(checkpoint=str(weights), device="cuda", max_length=8192).predict


MODEL = InternSmall.pinned("intern_decision_08b", 8192)
