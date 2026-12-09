"""The small interface through which the benchmark reaches hardware-specific behaviour.

The benchmark never imports a platform package. Every hook below resolves, at call time, the
platform module named by `DECISIONLIFT_PLATFORM` (local on workstations and VSC on the cluster). Another site supplies a package with
the same hook names: storage roots, execution-source checks, accelerator policy, container
identity and job execution. Hooks are thin so that tests can replace either side.
"""

from __future__ import annotations

from decisionlift.core.interfaces import Executor  # noqa: F401  (the platform interface)
from decisionlift.core.utils.paths import platform_module

#: Hook names a platform package must provide (checked by tests/test_import_boundaries.py).
HOOKS = (
    "on_cluster", "data_root", "scratch_root", "configured_root", "supports_publication_root",
    "check_if_present", "storage_policy_failures", "validate_accelerator",
    "require_cpu_staging", "cpu_cluster", "active_identity", "current_identity",
    "staging_environment", "control_runtime_marker", "require_export_allocation", "executor",
    "job_origin", "redact_paths",
)


def on_cluster() -> bool:
    """True on a node of the selected cluster platform (never on a workstation)."""
    return bool(platform_module().on_cluster())


def job_origin() -> str:
    """Label of the current job recorded as the `origin` of a published export."""
    return platform_module().job_origin()


def redact_paths(text: str) -> str:
    """Replace site-specific personal storage paths in saved text by their variable names.

    Every bundled platform contributes its patterns, so notebooks executed on a workstation
    still redact cluster paths that appear in records copied from the cluster.
    """
    from decisionlift.core.utils.paths import platform_registry

    return platform_registry().redact_paths(text)


def imported_copy_tag() -> str:
    """Regular expression of the file-name tag that validated cross-site imports append.

    Copies imported from any bundled platform keep their tag on every machine, so this is the
    union over the bundled platforms, not only the selected one.
    """
    from decisionlift.core.utils.paths import platform_registry

    return platform_registry().imported_copy_tag()


def check_if_present():
    """Refuse to run when a frozen execution-source receipt exists and the checkout differs."""
    return platform_module().check_if_present()


def storage_policy_failures(cluster: str | None = None) -> list[str]:
    """Storage-tier violations for scientific I/O on this allocation (empty when compliant)."""
    return platform_module().storage_policy_failures(cluster)


def validate_accelerator():
    """Apply the selected platform’s hardware policy before loading a model."""
    platform = platform_module()
    if hasattr(platform, "validate_accelerator"):
        return platform.validate_accelerator()
    return platform.reject_a100_allocation()


# Historical callers, including already sealed execution environments.
reject_a100_allocation = validate_accelerator


def require_cpu_staging():
    """Allow weight staging only on a connected CPU allocation."""
    return platform_module().require_cpu_staging()


def cpu_cluster() -> str:
    """The CPU cluster native to the selected durable storage."""
    return platform_module().cpu_cluster()


def active_identity():
    """The verified execution-container identity, or None outside a container."""
    return platform_module().active_identity()


def current_identity():
    """Code, configuration and runtime identity of a live hardware check."""
    return platform_module().current_identity()


def staging_environment(root):
    """Context manager directing large I/O to a native working set under `root`."""
    return platform_module().staging_environment(root)


def representation_inputs():
    """Context for reading shared feature inputs. Existing platforms use their normal root."""
    from contextlib import nullcontext

    factory = getattr(platform_module(), "representation_inputs", None)
    return factory() if factory else nullcontext()


def control_runtime_marker() -> str:
    """File name that marks a sealed CPU control runtime."""
    return platform_module().control_runtime_marker()


def require_export_allocation(study: str) -> None:
    """Exports read complete durable stores: refuse outside the platform's export allocation."""
    return platform_module().require_export_allocation(study)


def executor(kind: str = "batch") -> Executor:
    """The platform's executor (`batch` cluster submission or `local` subprocess)."""
    return platform_module().executor(kind)
