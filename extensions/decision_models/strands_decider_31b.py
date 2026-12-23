"""Strands Decider v2 2611. Shared state appears exactly once in the audit."""

from ._shared import Candidate, Prepared, module


def _engine(folder):
    return module(folder / "source/strands_decider", "strands_decider", "decision")


class StrandsDecider(Candidate):
    def encoder(self, folder):
        api = _engine(folder)
        tok = api.load_tokenizer(folder)

        def encode(request):
            result = api.render(api.Request.model_validate(request), tok, max_length=32768)
            question, = result.questions.values()
            return Prepared.from_ids(result.state_ids + question.question_ids, shared_count=result.input_tokens)

        return encode

    def runtime(self, weights, folder, torch):
        api = _engine(folder)
        engine = api.load_decision_engine(str(weights), device="cuda", max_batch=1)
        return lambda request: engine.evaluate(api.Request.model_validate(request)).model_dump(mode="json")


# The pinned core/readout.py rounds both probabilities and scores to four places.
MODEL = StrandsDecider.pinned("strands_decider_31b", 32768, probability_decimals=4)
