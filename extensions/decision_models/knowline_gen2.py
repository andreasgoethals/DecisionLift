"""KnowLine Gen2 uses publisher temperatures and the text-only HF backend."""

import sys

from decisionlift.features.questions.provider import QUESTION_ID

from ._shared import Candidate, Prepared, module, pair, read, tokenizer


def _engine(folder, weights=None):
    api = module(folder, "_dl_knowline2", "knowline_server")
    # Both files import each other by absolute name, even inside _render.
    if sys.modules.setdefault("knowline_server", api) is not api:
        raise ValueError("A different KnowLine release is already loaded")
    layout = module(folder, "_dl_knowline2", "knowline_layout")
    if sys.modules.setdefault("knowline_layout", layout) is not layout:
        raise ValueError("A different KnowLine layout is already loaded")
    backend = api.HF(str(weights), device="cuda") if weights else None
    return api.KnowLine(tokenizer(folder), backend, temperatures=read(folder, "temperatures.json"),
                         layout=layout.Layout(read_twice=True, twice_max_tokens=3000))


class KnowLineTwo(Candidate):
    def encoder(self, folder):
        engine = _engine(folder)

        def encode(request):
            _, prompts, _ = engine._render(**request, read_once=False)
            text = prompts[QUESTION_ID][0]
            return Prepared.from_ids(engine.processor.encode(text, add_special_tokens=False))

        return encode

    def runtime(self, weights, folder, torch):
        engine = _engine(folder, weights)
        return lambda request: pair(engine.run(**request))


MODEL = KnowLineTwo.pinned("knowline_gen2", 32768, read_twice_max_tokens=3000)
