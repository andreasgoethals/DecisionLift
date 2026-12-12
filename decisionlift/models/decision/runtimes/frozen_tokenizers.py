"""The frozen-tokenizer compatibility shim: the ONE framework module that imports `src`.

`src/jev/tokenization.py` and `src/jev/decision_tokenization.py` are preserved byte for byte
while audits use their fingerprints, so they keep their historical location and import names
(`src.jev`, whose alias finder maps their own old imports onto `decisionlift`). Runtimes that
need the historical counters import them from here, never from `src` directly
(`tests/test_import_boundaries.py`).
"""

from pathlib import Path

_PACKAGED = Path(__file__).resolve().parents[3] / "_frozen"
if _PACKAGED.is_dir():
    from ._packaged_counters import load

    tokenization, decision_tokenization = load(_PACKAGED)
else:
    from src.jev import decision_tokenization, tokenization

ExactCounter = tokenization.ExactCounter
#: The loaded frozen source files (checkout `src/jev/` or the wheel's `_frozen/src/jev/`).
#: Runtimes hash these, never a checkout-relative path, so counters also work when installed.
TOKENIZATION_FILE = Path(tokenization.__file__).resolve()
DECISION_TOKENIZATION_FILE = Path(decision_tokenization.__file__).resolve()

__all__ = ["DECISION_TOKENIZATION_FILE", "TOKENIZATION_FILE", "ExactCounter", "decision_tokenization",
           "tokenization"]
