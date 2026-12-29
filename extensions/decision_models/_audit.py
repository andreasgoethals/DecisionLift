"""Exercise the actual pinned publisher encoders on CPU, outside benchmark discovery."""

import argparse
import importlib
import os
from pathlib import Path

from decisionlift.core.interfaces import check_decision_model
from decisionlift.core.utils import paths
from decisionlift.evaluations.A.interventions.field_order import FieldOrder

from ._shared import _PINS, Counter


def _examples():
    state = 'A review with Unicode. Café ⽂. €'
    yield state, {"kind": "binary_probability"}
    yield state, {"kind": "choice", "allowed_answers": ["m", "f", "q"]}
    yield state, {
        "kind": "ordered_choice",
        "allowed_answers": [{"score": i, "meaning": f"anchor {i}"} for i in range(-4, 5)],
    }
    for size in (2, 7):
        fields = {"review": 'field: "double"\n Café', "missing": "", "other": "%_A !"}
        yield fields, {"kind": "choice", "allowed_answers": [str(i) for i in range(size)]}


def field_order_probe(model, counter):
    """Diagnose the unmodified publisher before spending a GPU slot on A2."""
    payload = {
        "state": {"task": "Estimate the outcome", "text": {"first": "Short text", "second": "Other words"}},
        "question": {"kind": "binary_probability", "text": "Is the outcome positive?"},
    }
    reverse = FieldOrder().transform(payload)
    original, changed = (model.native_input(counter, request) for request in (payload, reverse))
    if original != model.native_input(counter, payload) or changed != model.native_input(counter, reverse):
        raise ValueError("Unstable field-order token witness")
    return "preserves_order" if changed != original else "needs_presenter"


def inspect_inputs(name, root=None, stage=False, *, report=None):
    model = importlib.import_module("." + name, __package__).MODEL
    check_decision_model(model)
    if stage:
        model.stage_tokenizer()
    counter = Counter(model, root / name if root else paths.tokenizer_dir(name))
    counts = []
    for state, question in _examples():
        row = dict(state=state, question=dict(question, text="Estimate the outcome"))
        count = counter(row)
        key = model.native_input(counter, row)
        if count <= 0 or count != counter(row) or key != model.native_input(counter, row):
            raise ValueError(f"{name} produced inconsistent token plans")
        if key == model.native_input(counter, dict(row, state="An entirely different observation.")):
            raise ValueError(f"{name} ignored a change of state")
        counts.append(count)
    if report is not None:
        report["field_order"] = field_order_probe(model, counter)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(_PINS), help="Defaults to all candidates.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--root", type=Path, help="Pre-staged folder with a subdirectory per adapter.")
    inputs.add_argument("--stage", action="store_true", help="Download the locked source and tokenizer files first.")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    for name in [args.model] if args.model else sorted(_PINS):
        report = {}
        counts = inspect_inputs(name, args.root, args.stage, report=report)
        print(name, counts, report, flush=True)


if __name__ == "__main__":
    main()
