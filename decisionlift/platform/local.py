"""A single-machine platform: every `decisionlift.core.platform` hook without a cluster.

Select it with `DECISIONLIFT_PLATFORM=decisionlift.platform.local`. It has no storage tiers
(outputs stay under the checkout), no accelerator policy, no containers and no frozen
execution sources; commands run as local subprocesses in order. It is meant for running the
framework on a workstation or a CI runner, not for reproducing the cluster campaign.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
from pathlib import Path

from decisionlift.platform._allocation import allocated_cpus, temporary_directory  # noqa: F401


def on_cluster() -> bool:
    return False


def data_root() -> Path | None:
    return None


def scratch_root() -> Path | None:
    return None


def configured_root() -> Path | None:
    value = os.environ.get("DECISIONLIFT_DURABLE_ROOT") or os.environ.get("DECISIONLIFT_PROJECT_ROOT")
    return Path(value).expanduser().resolve() if value else None


def supports_publication_root(root: Path | None) -> bool:
    return root is not None and root.is_absolute()


def check_if_present():
    return {"frozen": False, "stage": "local"}


def storage_policy_failures(cluster: str | None = None) -> list[str]:
    return []


def validate_accelerator():
    return None


reject_a100_allocation = validate_accelerator


def require_cpu_staging():
    return None


def cpu_cluster() -> str:
    return "local"


def active_identity():
    return None


def current_identity():
    """The checkout's commit (or None outside Git); no container or runtime receipt exists."""
    from decisionlift.core.utils import paths

    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.REPO_ROOT,
                            capture_output=True, text=True, check=False)
    return {"platform": "local", "git_head": result.stdout.strip() or None}


def staging_environment(root):
    return contextlib.nullcontext(root)


def control_runtime_marker() -> str:
    return ".decisionlift-local-runtime"


def require_export_allocation(study: str) -> None:
    """One machine has no export allocation: exports read the configured durable root itself."""
    if configured_root() is None:
        raise RuntimeError(f"Build the {study} export against complete stores: set DECISIONLIFT_DURABLE_ROOT "
                           "or select the platform that holds them (DECISIONLIFT_PLATFORM)")


def job_context() -> dict:
    """No scheduler: a workstation process has no cluster or job identifier."""
    return {"cluster": None, "job_id": None}


def job_origin() -> str:
    import socket

    return f"local:{socket.gethostname()}"


def redact_paths(text: str) -> str:
    return text


def executor(kind: str = "batch"):
    """Both kinds run a local subprocess: there is no batch system on one machine."""
    from decisionlift.platform.executors import LocalExecutor

    if kind not in {"batch", "local"}:
        raise ValueError(f"Unknown executor kind: {kind}")
    return LocalExecutor()
