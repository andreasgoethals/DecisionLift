"""Karpo Decision 31B. Run the same block planner during the CPU audit and inference."""

from ._shared import Candidate, Prepared, module


def _api(folder):
    return module(folder / "source/karpo_decision", "karpo_decision", "decider")


class Karpo(Candidate):
    def encoder(self, folder):
        api = _api(folder)
        cfg = api.checkpoints.DecisionConfig.load(folder)
        proc = api.checkpoints.load_processor(folder, cfg.max_pixels)
        encoder = api.Encoder(proc, cfg.codes, api.template(cfg.template), cfg.marker)
        return lambda request: Prepared.from_ids(*(x.input_ids.tolist() for x in encoder.plan(request, 32768)))

    def runtime(self, weights, folder, torch):
        return _api(folder).Decider.from_pretrained(weights, device="cuda").decide


MODEL = Karpo.pinned("karpo_31b", 32768)
