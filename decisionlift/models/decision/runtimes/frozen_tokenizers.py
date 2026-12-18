"""Load the verified historical counters from the wheel or the source checkout.

Use the same isolated loader in either layout. Never depend on a top-level
`src` package on the caller's import path.
"""

from pathlib import Path

from ._packaged_counters import load

_PACKAGE = Path(__file__).resolve().parents[3]
_PACKAGED = _PACKAGE / "_frozen"
tokenization, decision_tokenization = load(_PACKAGED if _PACKAGED.is_dir() else _PACKAGE.parent)

ExactCounter = tokenization.ExactCounter
#: The loaded frozen source files (checkout `src/jev/` or the wheel's `_frozen/src/jev/`).
#: Runtimes hash these, never a checkout-relative path, so counters also work when installed.
TOKENIZATION_FILE = Path(tokenization.__file__).resolve()
DECISION_TOKENIZATION_FILE = Path(decision_tokenization.__file__).resolve()

__all__ = ["DECISION_TOKENIZATION_FILE", "TOKENIZATION_FILE", "ExactCounter", "decision_tokenization",
           "tokenization"]
