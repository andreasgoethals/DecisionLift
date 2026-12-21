"""Open-Jev 1.1 uses a pinned Qwen base and a calibrated, independent candidate scorer."""

from ._shared import Candidate, Prepared, module, tokenizer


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
                    sequences.append(tok(text, truncation=False)["input_ids"])
            return Prepared.from_ids(*sequences)

        return encode

    def runtime(self, weights, folder, torch):
        from huggingface_hub import snapshot_download

        api = module(folder / "source/jev", "jev", "serving")
        # The publisher reopens its named base. Require that exact snapshot in the offline cache.
        snapshot_download(self.checkpoint_settings["base_model"],
                          revision=self.checkpoint_settings["base_model_revision"], local_files_only=True)
        return api.load_predictor(checkpoint=weights / "package/checkpoint", device="cuda:0", max_length=4096,
                                  batch_size=1, prefix_cache=False).predict


MODEL = OpenJev.pinned("open_jev_27b", 255 * 4096, per_sequence_tokens=4096, prefix_cache=False, candidate_batch_size=1)
