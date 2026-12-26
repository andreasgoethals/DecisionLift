"""Mapika Decider. The publisher counts shared state once for isolated score levels."""

from dataclasses import replace
from types import SimpleNamespace

from ._shared import Candidate, Prepared, module, read, tokenizer


class Mapika(Candidate):
    # The pinned systemone.format_answer rounds the expectation independently.
    score_decimals = 2

    def encoder(self, folder):
        api = module(folder / "source/decider", "decider", "infer")
        schema = module(folder / "source/decider", "decider", "systemone")
        cfg = read(folder, "decider_config.json")
        if api.resolve_layout(cfg) != "plain":
            raise ValueError("The audited Mapika checkpoint uses plain prompts")
        settings = SimpleNamespace(m=SimpleNamespace(tok=tokenizer(folder)), chat=None,
                                   neutralize_none=cfg.get("neutralize_none", True),
                                   isolated_levels=cfg.get("isolated_levels", False),
                                   schema_first=cfg.get("schema_first", False))

        def encode(request):
            # One token of headroom lets us reject overlong examples before inference.
            _, _, items = api.Decider._system_one_items(settings, **request, max_state_tokens=32769)
            return Prepared.from_ids(*(x["ids"] for x in items), shared_count=schema.unique_tokens(items))

        return encode

    def runtime(self, weights, folder, torch):
        api = module(folder / "source/decider", "decider", "infer")
        model = api.Decider(str(weights), device="cuda", use_graphs=True)
        return lambda request: model.system_one(**request, independent=True, max_state_tokens=32768)


MODEL = replace(
    Mapika.pinned("mapika_2b", 9 * 32768, per_sequence_tokens=32768, independent=True, probability_decimals=4),
    probability_policy="mapika-four-decimal-simplex-v1",
    score_policy="mapika-two-decimal-score-four-decimal-probabilities-v1",
)
