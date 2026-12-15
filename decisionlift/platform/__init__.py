"""Platform adapters behind `decisionlift.core.platform` (`local`, `slurm`, `vsc`; see README.md).

The framework reaches a platform only through the hooks of `decisionlift.core.platform`,
resolved by `DECISIONLIFT_PLATFORM`: a bundled short name (`local`, `slurm`, `vsc`), the name of
an entry point in the `decisionlift.platforms` group, or an importable module path. Without
it, the VSC adapter is selected when its environment is detected, otherwise `local`.
"""

import importlib
import os

#: Bundled adapters by short name.
BUNDLED = {"local": "decisionlift.platform.local", "slurm": "decisionlift.platform.slurm",
           "vsc": "decisionlift.platform.vsc"}
#: Entry-point group through which another package registers its adapter.
ENTRY_POINT_GROUP = "decisionlift.platforms"


def resolve(name: str):
    """The adapter named `name` (short name, entry point or module path)."""
    if name in BUNDLED:
        return importlib.import_module(BUNDLED[name])
    from importlib.metadata import entry_points

    found = [ep for ep in entry_points(group=ENTRY_POINT_GROUP) if ep.name == name]
    if len(found) > 1:
        raise ValueError(f"Several installed packages register the platform {name!r}")
    if found:
        return found[0].load()
    return importlib.import_module(name)


def selected():
    """Resolve the configured deployment or detect a bundled cluster from its environment."""
    if name := os.environ.get("DECISIONLIFT_PLATFORM"):
        return resolve(name)
    from decisionlift.platform import local, vsc

    return vsc if vsc.matches_environment(os.environ) else local


def reference_entrypoint(gate):
    from decisionlift.platform import vsc

    return vsc.REVIEW_ENTRYPOINTS[gate]


def reference_limits():
    from decisionlift.platform import vsc

    return vsc.allocation_limits()


def reviewed_execution(kind: str, receipt: dict) -> bool:
    """The registered study uses one fixed site policy across reviewing machines."""
    from decisionlift.platform import vsc

    return vsc.reviewed_execution(kind, receipt)


def imported_copy_tag() -> str:
    """Union of the bundled platforms' import tags (a regular expression, possibly empty)."""
    from decisionlift.platform import local, vsc

    tags = [tag for p in (local, vsc) if (tag := getattr(p, "IMPORTED_COPY_TAG", None))]
    return "|".join(f"(?:{tag})" for tag in tags) or "(?!)"


def redact_paths(text: str, *, account=None) -> str:
    """Apply every bundled platform's path redactions (and the selected one's, if external)."""
    from decisionlift.platform import local, vsc

    platforms = {local, vsc}
    if os.environ.get("DECISIONLIFT_PLATFORM"):
        platforms.add(selected())
    for platform in sorted(platforms, key=lambda m: getattr(m, "__name__", repr(m))):
        text = platform.redact_paths(text)
    return text.replace(account, "$SLURM_JOB_ACCOUNT") if account else text
