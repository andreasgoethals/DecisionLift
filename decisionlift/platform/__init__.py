"""Executors and hardware platforms behind `core.platform` (`local`, `vsc`).

The framework reaches a platform only through the hooks of `decisionlift.core.platform`,
resolved by name (`DECISIONLIFT_PLATFORM`). Workstations default to local execution.
"""

import importlib
import os


def selected():
    """Resolve the configured deployment or detect a bundled cluster from its environment."""
    if name := os.environ.get("DECISIONLIFT_PLATFORM"):
        return importlib.import_module(name)
    from decisionlift.platform import local, vsc

    return vsc if vsc.matches_environment(os.environ) else local


def imported_copy_tag() -> str:
    """Union of the bundled platforms' import tags (a regular expression, possibly empty)."""
    from decisionlift.platform import local, vsc

    tags = [tag for p in (local, vsc) if (tag := getattr(p, "IMPORTED_COPY_TAG", None))]
    return "|".join(f"(?:{tag})" for tag in tags) or "(?!)"


def redact_paths(text: str) -> str:
    """Apply every bundled platform's path redactions (and the selected one's, if external)."""
    from decisionlift.platform import local, vsc

    platforms = {local, vsc}
    if os.environ.get("DECISIONLIFT_PLATFORM"):
        platforms.add(selected())
    for platform in sorted(platforms, key=lambda m: m.__name__):
        text = platform.redact_paths(text)
    return text
