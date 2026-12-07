"""Load one pinned publisher package without exposing its parent on the process search path."""

import importlib.machinery
import importlib.util
import sys
import threading
from pathlib import Path

_LOCK = threading.RLock()


def load_package(name: str, folder: Path) -> None:
    folder = folder.resolve(strict=True)
    with _LOCK:
        existing = sys.modules.get(name)
        if existing is not None:
            if [Path(p).resolve() for p in getattr(existing, "__path__", ())] != [folder]:
                raise ValueError(f"A different {name} package is already imported")
            return
        init = folder / "__init__.py"
        if init.is_file():
            spec = importlib.util.spec_from_file_location(name, init, submodule_search_locations=[str(folder)])
        else:
            spec = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
            spec.submodule_search_locations = [str(folder)]
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            if init.is_file():
                spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
