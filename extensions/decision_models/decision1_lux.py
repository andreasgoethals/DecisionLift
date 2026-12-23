"""Decision 1.0 Lux. Use the Qwen runtime's segmented input and calibrated head."""

from decisionlift.features.questions.provider import QUESTION_ID

from ._shared import Candidate, Prepared, module, tokenizer


def _api(folder, name):
    return module(folder, "_decisionlift_lux", name)


class Lux(Candidate):
    def encoder(self, folder):
        schema = _api(folder, "decision1_system_one")
        runtime = _api(folder, "decision1_qwen").QwenRuntime(
            None, tokenizer(folder), None, self.checkpoint_settings["context_tokens"], "preserve_json_null"
        )

        def encode(request):
            questions = request["questions"]
            state = schema.validate_request(request["state"], questions)
            clean = schema.validate_question(QUESTION_ID, questions[QUESTION_ID])
            row = schema.build_row(
                QUESTION_ID, state, clean, noul_default_false=runtime.noul_default_false,
                noul_default_true=runtime.noul_default_true, noul_explicit_null=runtime.noul_explicit_null,
            )
            return Prepared.from_ids(runtime.encode(row, {})["ids"])

        return encode

    def runtime(self, weights, folder, torch):
        model = _api(folder, "modeling_decision1").Decision1Model.from_pretrained(
            str(weights), device="cuda:0", local_files_only=True
        )
        return lambda request: model.system_one(**request)


MODEL = Lux.pinned("decision1_lux", 16384)
