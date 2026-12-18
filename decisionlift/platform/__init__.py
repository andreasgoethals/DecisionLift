"""Platform resolution. Installed copies ship only local and generic Slurm execution.

Checkout deployments live outside the distribution. Mount only the trusted sibling
directory on this package's search path, so recorded launcher names remain importable.
An installed package never discovers adapters in the caller's working directory.
"""

import json
import os
import re
from importlib import import_module
from pathlib import Path

from decisionlift.core.utils import structure

BUNDLED = {"local": "decisionlift.platform.local", "slurm": "decisionlift.platform.slurm"}
ENTRY_POINT_GROUP = "decisionlift.platforms"
_ROOT = Path(__file__).resolve().parents[1]
_REFERENCE = json.loads((_ROOT / "suites" / "reference.json").read_bytes())
_DEPLOYMENTS = _ROOT.parent / "deployments" / "adapters"
_CHECKOUT = {}
if not structure.INSTALLED and (_DEPLOYMENTS / "vsc" / "__init__.py").is_file():
    __path__.append(str(_DEPLOYMENTS))
    _CHECKOUT["vsc"] = "decisionlift.platform.vsc"


def resolve(name: str):
    """Select a bundled adapter, a checkout deployment, an entry point or a module."""
    if module := BUNDLED.get(name) or _CHECKOUT.get(name):
        return import_module(module)
    from importlib.metadata import entry_points

    found = [ep for ep in entry_points(group=ENTRY_POINT_GROUP) if ep.name == name]
    if len(found) > 1:
        raise ValueError(f"Several installed packages register the platform {name!r}")
    if found:
        return found[0].load()
    if name == "vsc":
        raise RuntimeError("The reference VSC deployment requires its study checkout")
    return import_module(name)


def selected():
    """An explicit platform wins. Only the reference checkout supports auto-detection."""
    if name := os.environ.get("DECISIONLIFT_PLATFORM"):
        return resolve(name)
    if "vsc" in _CHECKOUT:
        adapter = resolve("vsc")
        if adapter.matches_environment(os.environ):
            return adapter
    return resolve("local")


def reference_entrypoint(gate):
    return _REFERENCE["REVIEW_ENTRYPOINTS"][gate]


def reference_limits():
    from decisionlift.core.platform import AllocationLimits

    return AllocationLimits(**_REFERENCE["limits"])


def reviewed_execution(kind: str, receipt: dict) -> bool:
    """Review archived evidence identically on every machine, without a scheduler."""
    required = _REFERENCE["receipts"].get(kind)
    if not required:
        raise ValueError(f"No reviewed execution policy for {kind!r}")
    if any(receipt.get(key) != value for key, value in required.items()):
        return False
    job = receipt.get("job_id")
    return kind != "meaning_swap" or (isinstance(job, str) and job.isascii() and job.isdigit())


def imported_copy_tag() -> str:
    """Recognize historical file tags without requiring the producing site."""
    tags = [_REFERENCE["IMPORTED_COPY_TAG"], getattr(selected(), "IMPORTED_COPY_TAG", None)]
    return "|".join(f"(?:{tag})" for tag in tags if tag) or "(?!)"


def redact_reference_paths(text: str) -> str:
    for pattern, variable in _REFERENCE["PATH_REDACTIONS"]:
        text = re.sub(pattern, variable, text)
    return text


def redact_paths(text: str, *, account=None) -> str:
    """Sanitize archived paths, workstation paths and active deployment paths."""
    from decisionlift.platform import local

    text = local.redact_paths(redact_reference_paths(text))
    if os.environ.get("DECISIONLIFT_PLATFORM"):
        text = selected().redact_paths(text)
    account = account or os.environ.get("SLURM_JOB_ACCOUNT")
    if not account:
        return text
    # Short allocation names can also occur inside model and metric names.
    return re.sub(rf"(?<!\w){re.escape(account)}(?!\w)", "$SLURM_JOB_ACCOUNT", text)
