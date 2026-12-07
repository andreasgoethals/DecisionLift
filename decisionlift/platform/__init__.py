"""Executors and hardware platforms behind `core.platform` (`local`, `vsc`).

The framework reaches a platform only through the hooks of `decisionlift.core.platform`,
resolved by name (`DECISIONLIFT_PLATFORM`). Workstations default to local execution.
"""

import os
from importlib import import_module


def selected():
    """Resolve the configured deployment or detect a bundled cluster from its environment."""
    if name := os.environ.get("DECISIONLIFT_PLATFORM"):
        return import_module(name)
    from decisionlift.platform import local, vsc

    return vsc if vsc.matches_environment(os.environ) else local
