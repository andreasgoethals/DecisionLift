"""Starlord's calibrated SystemOne path, including the score head."""

import importlib
import sys
from contextlib import contextmanager
from pathlib import Path

from ._shared import Candidate, Prepared, tokenizer


@contextmanager
def _imports(folder):
    # The publisher uses flat, absolute imports. Refuse collisions in a shared interpreter.
    root = (folder / "inference").resolve()
    old = sys.path.copy()
    for path in root.rglob("*.py"):
        base = root / "vendor" if path.is_relative_to(root / "vendor") else root
        relative = path.relative_to(base).with_suffix("")
        name = ".".join(relative.parent.parts if path.name == "__init__.py" else relative.parts)
        existing = sys.modules.get(name)
        if existing and Path(getattr(existing, "__file__", "") or "").resolve() != path:
            raise ValueError(f"Starlord needs an isolated environment for {name}")
    try:
        sys.path[:0] = [str(root / "vendor"), str(root)]
        yield
    finally:
        sys.path[:] = old


class Starlord(Candidate):
    def encoder(self, folder):
        with _imports(folder):
            api = importlib.import_module("native")
        tok = tokenizer(folder)
        catalog = api.build_symbol_catalog(tok, 512)
        return lambda request: Prepared.from_ids(api.encode_joint_spans(tok, request, catalog, 131072).input_ids)

    def runtime(self, weights, folder, torch):
        with _imports(folder):
            api = importlib.import_module("serve_systemone")
            engine = api.DecisionEngine(str(weights))

        def run(request):
            compiled = api.compile_request(request, max_choice_options=512)
            raw, count = engine.predict_probabilities(**request)
            values = {}
            for item in compiled.questions:
                calibrated = api.calibrate(item.question_type, raw[item.question_id])
                values[item.question_id] = [calibrated[key] for key in item.option_ids]
            return api.format_response(model=self.model, compiled=compiled, probabilities=values,
                                       input_tokens=count)

        return run


MODEL = Starlord.pinned("starlord_27b", 131072, calibration="jevbench")
