"""Load the published counter sources without claiming the top-level `src` package."""
from __future__ import annotations

import builtins
import hashlib
import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

from decisionlift.core.utils import paths

CHECKSUMS = {
    "tokenization": "517c0980996cf85a6e7324dae5c325d47f85a407b4943ba64935e450788adff1",
    "decision_tokenization": "9c70f3c06c284f682bd8236a0ab57e15f23712e1149349736c3319f73f5c11f7",
}
IMPORTS = {
    "src.jev.provider": "decisionlift.features.questions.provider",
    "src.jev.requests": "decisionlift.features.questions.requests",
    "src.cluster.preflight": "decisionlift.core.platform",
    "src.utils.config": "decisionlift.core.utils.config",
    "src.utils.serialization": "decisionlift.core.utils.serialization",
}


def load(root: Path) -> tuple[ModuleType, ModuleType]:
    sources = root / "src" / "jev"
    loaded = SimpleNamespace()
    # Counter identities include the installed source bytes; runtime data still uses the
    # caller's configured workspace. This proxy is visible only to the two frozen modules.
    class CounterPaths:
        REPO_ROOT = root

        def __getattr__(self, name):
            return getattr(paths, name)

    utils = SimpleNamespace(paths=CounterPaths())

    def historical_import(name, globals=None, locals=None, fromlist=(), level=0):
        if not level and name in IMPORTS:
            return importlib.import_module(IMPORTS[name])
        if not level and name == "src.jev":
            return loaded
        if not level and name == "src.utils":
            return utils
        return builtins.__import__(name, globals, locals, fromlist, level)

    for stem, expected in CHECKSUMS.items():
        file = sources / f"{stem}.py"
        content = file.read_bytes()
        if hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Frozen counter source differs from its release: {stem}")
        module = ModuleType(f"{__package__}._frozen_{stem}")
        module.__file__ = str(file)
        module.__dict__["__builtins__"] = {**vars(builtins), "__import__": historical_import}
        sys.modules[module.__name__] = module  # Dataclass resolves annotations through its module.
        try:
            exec(compile(content, str(file), "exec"), module.__dict__)
        except BaseException:
            del sys.modules[module.__name__]
            raise
        setattr(loaded, stem, module)
    return loaded.tokenization, loaded.decision_tokenization
