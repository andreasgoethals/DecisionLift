"""The platform adapter interface: how the framework reaches hardware-specific behaviour.

The framework (datasets, models, features, evaluations, results, reporting) never imports a
platform package. It calls the functions below, and each resolves, at call time, the adapter
selected by `DECISIONLIFT_PLATFORM` (`decisionlift.platform.selected`):

* `local` (default on a workstation): one machine, outputs under the checkout, subprocesses;
* `slurm`: any Slurm cluster with a shared file system (local storage, `sbatch` cells);
* `vsc`: the KU Leuven VSC deployment (storage tiers, sealed containers, Mindwell Slurm);
* any other name: an entry point in the `decisionlift.platforms` group or a module path.

An adapter is a module (or object) providing every name in `HOOKS` with the signatures of
`Platform`; `OPTIONAL_HOOKS` fall back to the defaults below when absent. The contract and a
worked example are in `decisionlift/platform/README.md`. Hooks are thin so that tests can
replace either side.
"""

from __future__ import annotations

import re
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from decisionlift.core.interfaces import Executor  # noqa: F401  (the platform interface)
from decisionlift.core.utils.paths import platform_module


@runtime_checkable
class Platform(Protocol):
    """The hooks a platform adapter implements (module-level functions in the bundled ones)."""

    # -- where data lives
    def on_cluster(self) -> bool:
        """True when the adapter's storage tiers apply (durable roots are then required)."""
    def data_root(self) -> Path | None:
        """Personal/home storage holding the checkout and compact outputs; None = the checkout."""
    def scratch_root(self) -> Path | None:
        """Purgeable native scratch for temporary working sets, or None."""
    def configured_root(self) -> Path | None:
        """The configured durable root for large outputs, or None."""
    def supports_publication_root(self, root: Path | None) -> bool:
        """Whether `root` may hold immutable public prediction artifacts."""
    def storage_policy_failures(self, cluster: str | None = None) -> list[str]:
        """Storage-tier violations for scientific I/O here (empty when compliant)."""
    def staging_environment(self, root) -> AbstractContextManager:
        """Context directing large I/O to a native working set under `root`."""

    # -- what may run here
    def check_if_present(self):
        """Refuse to run when a frozen execution-source receipt exists and the checkout differs."""
    def validate_accelerator(self) -> None:
        """Apply the site's hardware policy before a model loads (raise to refuse)."""
    def require_cpu_staging(self) -> None:
        """Allow weight staging only where the site permits it (raise to refuse)."""
    def cpu_cluster(self) -> str:
        """Name of the CPU cluster native to the selected storage."""
    def require_export_allocation(self, study: str) -> None:
        """Refuse a full-store export outside an allocation that can read the complete stores."""

    # -- identities and provenance
    def active_identity(self) -> dict | None:
        """The verified execution-container identity, or None outside a container."""
    def current_identity(self) -> dict:
        """Code, configuration and runtime identity of a live hardware check."""
    def control_runtime_marker(self) -> str:
        """File name marking a sealed CPU control runtime."""
    def job_origin(self) -> str:
        """Label of the current job, recorded as the `origin` of a published export."""
    def redact_paths(self, text: str) -> str:
        """Replace site-specific personal storage paths in saved text by variable names."""

    # -- execution
    def executor(self, kind: str = "batch") -> Executor:
        """`batch`: the site's scheduler (or local subprocesses); `local`: this host."""


#: Hook names a platform package must provide (checked by tests/test_import_boundaries.py).
HOOKS = (
    "on_cluster", "data_root", "scratch_root", "configured_root", "supports_publication_root",
    "check_if_present", "storage_policy_failures", "validate_accelerator",
    "require_cpu_staging", "cpu_cluster", "active_identity", "current_identity",
    "staging_environment", "control_runtime_marker", "require_export_allocation", "executor",
    "job_origin", "redact_paths",
)
#: Hooks with a framework default when an adapter omits them.
OPTIONAL_HOOKS = (
    "representation_inputs", "allocation_limits", "job_context", "allocated_cpus", "job_partition", "temporary_directory",
    "require_training_allocation", "predictor_checkpoint", "publisher_checkpoint",
)


def check_platform(adapter=None) -> dict:
    """Validate an adapter's callable interface without running a job or touching storage."""
    from inspect import isclass, signature

    from decisionlift.core.utils.paths import platform_registry

    try:
        if isinstance(adapter, str):
            adapter = platform_registry().resolve(adapter)
        if adapter is None:
            adapter = platform_module()
    except (ImportError, RuntimeError) as exc:
        raise ValueError(f"Cannot load platform {adapter!r}: {exc}") from exc
    if isclass(adapter):
        raise ValueError("Provide a platform module or an instance of the platform class")
    failures = []
    # Validate exactly the positional calls made by the public wrappers.
    optional_arity = {"require_training_allocation": 2, "predictor_checkpoint": 1, "publisher_checkpoint": 1}
    for name in (*HOOKS, *OPTIONAL_HOOKS):
        if name in OPTIONAL_HOOKS and not hasattr(adapter, name):
            continue
        method = getattr(adapter, name, None)
        contract = getattr(Platform, name, None)
        if not callable(method) or getattr(method, "__func__", method) is contract:
            failures.append(name)
            continue
        if contract is None:
            arities = (optional_arity.get(name, 0),)
        else:
            args = list(signature(contract).parameters.values())[1:]
            arities = (len(args), sum(arg.default is arg.empty for arg in args))
        try:
            implementation = signature(method)
            for arity in arities:
                implementation.bind(*([None] * arity))
        except (ValueError, TypeError):
            failures.append(name)
    if failures:
        raise ValueError("Missing or incompatible platform hooks: " + ", ".join(failures))
    return {"platform": getattr(adapter, "__name__", type(adapter).__name__),
            "required": list(HOOKS),
            "optional": [n for n in OPTIONAL_HOOKS if callable(getattr(adapter, n, None))]}


def job_context() -> dict:
    """`{"cluster", "job_id"}` of the current scheduler job (both None when there is none)."""
    hook = getattr(platform_module(), "job_context", None)
    context = hook() if hook else {}
    return {"cluster": context.get("cluster"), "job_id": context.get("job_id")}


@dataclass(frozen=True)
class AllocationLimits:
    cores_per_gpu: int
    host_mib_per_gpu: int
    vram_bytes: int
    cpu_node_cores: int
    cpu_mib_per_core: int
    gpu_mib_per_core: int
    gpu_family: str | None = None
    time_buckets_hours: tuple[int, ...] = (2, 6, 12, 24, 48, 72)

    def __post_init__(self):
        buckets = tuple(self.time_buckets_hours)
        if (not buckets or any(type(h) is not int or h < 1 for h in buckets)
                or buckets != tuple(sorted(set(buckets)))):
            raise ValueError("Expected increasing positive hour buckets")
        object.__setattr__(self, "time_buckets_hours", buckets)
        if self.gpu_family is not None and (not isinstance(self.gpu_family, str) or not self.gpu_family.strip()):
            raise ValueError("Invalid GPU family")

    def accepts_gpu(self, name):
        return bool(isinstance(name, str) and name.strip() and
                    (self.gpu_family is None or re.search(rf"\b{re.escape(self.gpu_family)}\b", name)))


def allocation_limits() -> AllocationLimits:
    """Size a batch job for the selected site, or review the reference plan offline."""
    from decisionlift.core.utils.paths import platform_registry

    hook = getattr(platform_module(), "allocation_limits", None)
    return hook() if hook else platform_registry().reference_limits()


def allocation_receipt() -> dict:
    """Allocation recorded with paired interventions, including the execution queue."""
    return {**job_context(), "partition": getattr(platform_module(), "job_partition", lambda: None)()}


def reference_entrypoint(gate: str) -> str:
    """Recorded launcher name for one of the reference study's qualification gates."""
    from decisionlift.core.utils.paths import platform_registry

    return platform_registry().reference_entrypoint(gate)


def reviewed_execution(kind: str, receipt: dict) -> bool:
    """Apply the reference study's evidence policy, even when reviewing a copy offline."""
    from decisionlift.core.utils.paths import platform_registry

    return platform_registry().reviewed_execution(kind, receipt)


def require_training_allocation(provider: str, runtime: dict) -> str:
    """An adapter must explicitly authorize supervised encoder training."""
    authorize = getattr(platform_module(), "require_training_allocation", None)
    if not authorize:
        raise RuntimeError("Encoder training requires a reviewed allocation")
    return authorize(provider, runtime)


def temporary_directory():
    """Job-local working directory or the machine's normal temporary space."""
    import os

    hook = getattr(platform_module(), "temporary_directory", None)
    return hook() if hook else os.environ.get("TMPDIR")


def predictor_checkpoint(value):
    """Resolve a local predictor file under the selected checkpoint root."""
    from decisionlift.core.utils import paths

    # Local users may name an explicit absolute asset. A relative pin always
    # starts at the configured checkpoint tree, including on shared filesystems.
    pin = Path(value)
    if not pin.is_absolute() and (pin.anchor or ".." in pin.parts):
        raise ValueError("Relative predictor asset escapes the checkpoint tree")
    hook = getattr(platform_module(), "predictor_checkpoint", None)
    return hook(value) if hook else paths.checkpoints_dir() / pin


def publisher_checkpoint(value):
    """Some publishers accept remote names where a deployment may require a local file."""
    hook = getattr(platform_module(), "publisher_checkpoint", None)
    return hook(value) if hook else value


def allocated_cpus(default: int | None = None) -> int:
    """CPUs allocated to this process: the scheduler's allocation when the platform reports one,
    else the CPUs in this process's affinity mask (all logical CPUs where there is no mask)."""
    import os

    hook = getattr(platform_module(), "allocated_cpus", None)
    reported = hook() if hook else None
    if reported:
        return max(1, int(reported))
    if default is not None:
        return max(1, int(default))
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def on_cluster() -> bool:
    """True on a node of the selected cluster platform (never on a workstation)."""
    return bool(platform_module().on_cluster())


def job_origin() -> str:
    """Label of the current job recorded as the `origin` of a published export."""
    return platform_module().job_origin()


def redact_paths(text: str, *, account=None) -> str:
    """Replace site-specific personal storage paths in saved text by their variable names.

    Every bundled platform contributes its patterns, so notebooks executed on a workstation
    still redact cluster paths that appear in records copied from the cluster.
    """
    from decisionlift.core.utils.paths import platform_registry

    return platform_registry().redact_paths(text, account=account)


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
