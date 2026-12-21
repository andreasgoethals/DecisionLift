"""Nemotron 3.5 Decision 8B (BF16), publisher decision attention."""

from ._shared import Candidate, Prepared, module, tokenizer


class Nemotron(Candidate):
    def encoder(self, folder):
        tok = tokenizer(folder)
        config = module(folder, "_dl_nemotron", "decision_utils").DecisionConfig.from_pretrained(str(folder))

        def encode(request):
            batches = config.prepare_inputs(request, tok)
            return Prepared.from_ids(*(x["input_ids"].reshape(-1).tolist() for x, _ in batches))

        return encode

    def runtime(self, weights, folder, torch):
        cls = module(folder, "_dl_nemotron", "modeling_nemotron_decision").NemotronForDecision
        model = cls.from_pretrained(str(weights), local_files_only=True, dtype=torch.bfloat16).eval().to("cuda")
        tok = tokenizer(folder)
        return lambda request: model.system_one(**request, tokenizer=tok)


MODEL = Nemotron.pinned("nemotron_decision_8b", 131072)
