"""Clef 2 uses a Qwen4 processor and a joint schema head."""

from dataclasses import replace

from ._shared import Candidate, Prepared, module


class ClefTwo(Candidate):
    def encoder(self, folder):
        from transformers import AutoProcessor

        api = module(folder, "_dl_clef2", "joint_schema_model")
        processor = AutoProcessor.from_pretrained(folder, trust_remote_code=True, local_files_only=True)

        def encode(request):
            # The stock encoder slices to max_length. One extra token detects any overflow.
            record = api.encode_record(processor.tokenizer, dict(request, model=self.model),
                                       max_length=16385, processor=processor)
            return Prepared.from_ids(record.input_ids)

        return encode

    def runtime(self, weights, folder, torch):
        api = module(folder, "_dl_clef2", "joint_schema_model")
        model, processor = api.load_release_model(weights, device="cuda")
        return lambda request: api.systemone(model, processor, dict(request, model=self.model))


# The pinned joint_schema_model.systemone_answer rounds both fields to four places.
MODEL = replace(
    ClefTwo.pinned("clef_2", 16384, probability_decimals=4),
    probability_policy="clef-four-decimal-simplex-v1",
    score_policy="clef-four-decimal-envelope-v1",
)
