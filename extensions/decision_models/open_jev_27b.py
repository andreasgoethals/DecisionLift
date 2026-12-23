"""Open-Jev 1.1 uses a pinned Qwen base and a calibrated, independent candidate scorer."""

from ._shared import Candidate, Prepared, module, read, tokenizer, verified_base


class OpenJev(Candidate):
    def encoder(self, folder):
        api = module(folder / "source/jev", "jev", "api")
        tok = tokenizer(folder / "base")

        def encode(request):
            sequences = []
            for row in api.compile_request(request["state"], request["questions"]):
                for prompt in api.candidate_prompts(row):
                    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                                   tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False)
                    # Match the publisher's batched tokenizer call, including its defaults.
                    sequences.append(tok(text, truncation=False)["input_ids"])
            return Prepared.from_ids(*sequences)

        return encode

    def runtime(self, weights, folder, torch):
        # DecisionModel.load reopens the base named by the adapter configuration.
        cfg = self.checkpoint_settings
        saved = read(weights, "package/checkpoint/model.json")
        if (saved["model_id"], saved["revision"]) != (cfg["base_model"], cfg["base_model_revision"]):
            raise ValueError("Open-Jev requests a different base checkpoint")
        verified_base(cfg)
        api = module(folder / "source/jev", "jev", "serving")
        return api.load_predictor(checkpoint=weights / "package/checkpoint", device="cuda:0", max_length=4096,
                                  batch_size=1, prefix_cache=False).predict


MODEL = OpenJev.pinned("open_jev_27b", 255 * 4096, per_sequence_tokens=4096, prefix_cache=False, candidate_batch_size=1)
