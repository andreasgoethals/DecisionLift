"""The VSC (KU Leuven) hardware platform: Slurm, storage tiers, containers, staging, ledgers.

Everything hardware or cluster specific lives here. The benchmark reaches it only through
`decisionlift.core.platform`, whose `HOOKS` are the functions below; another site replaces this
package (or points `DECISIONLIFT_PLATFORM` at its own) and keeps these names. This module
imports only the standard library at load time: `decisionlift.core.utils.paths` asks it for storage roots.
"""

from __future__ import annotations

import os
from pathlib import Path

from decisionlift.platform._allocation import (  # noqa: F401
    allocated_cpus,
    job_context,
    job_partition,
    temporary_directory,
)

# -- storage roots (stdlib only; paths.py calls these while importing) ---------------------
REVIEW_ENTRYPOINTS = {"0": "decisionlift.platform.vsc.experiment_zero", "B0": "decisionlift.platform.vsc.preflight"}
STAGING_ALIASES = ("VSC_PROJECT_ROOT", "VSC_STAGING_ROOT")


def matches_environment(environ) -> bool:
    keys = ("VSC_DATA", "VSC_SCRATCH_GPFS1", "VSC_PROJECT_ROOT", "VSC_STAGING_ROOT")
    return any(environ.get(k) for k in keys) or environ.get("SLURM_CLUSTER_NAME") in {"mindwell", "wice"}


def supports_publication_root(root: Path | None) -> bool:
    return root is not None and root.as_posix().startswith("/gpfs") and "/project/" in root.as_posix()


supports_native_gpfs_project = supports_publication_root


def on_cluster() -> bool:
    """True on a VSC node. `$VSC_DATA` is set by the site and by nothing else."""
    return bool(os.environ.get("VSC_DATA"))


def data_root() -> Path | None:
    """Personal DATA (backed up; the repository lives here on VSC), None off-cluster."""
    value = os.environ.get("VSC_DATA")
    return Path(value) if value else None


def scratch_root() -> Path | None:
    """Native scratch (purged after 30 days without access), None off-cluster."""
    value = os.environ.get("VSC_SCRATCH")
    return Path(value) if value else None


def configured_root() -> Path | None:
    """The selected durable PROJECT allocation (environment or ignored local file)."""
    from decisionlift.platform.vsc.storage_config import configured_root as root

    return root()


# -- execution policy ----------------------------------------------------------------------
#: Variable naming the frozen execution-source worktree of a job (scripts/slurm/_execution_checkout.sh).
EXECUTION_ROOT_VARIABLE = "DECISIONLIFT_EXECUTION_ROOT"


def import_origin_failure(module_file: str | None = None, *, cwd: Path | None = None,
                          environ: dict | None = None) -> str | None:
    """Why the imported `decisionlift` is not the job's own checkout (None when it is).

    The package is imported from the working directory (flat layout, no PYTHONPATH). A job
    must run the checkout it was submitted from, or the frozen execution-source worktree named
    by `DECISIONLIFT_EXECUTION_ROOT`, never a stale installed copy or another checkout.
    """
    if module_file is None:
        import decisionlift

        module_file = decisionlift.__file__
    environ = os.environ if environ is None else environ
    origin = Path(module_file).resolve().parent
    roots = [Path.cwd() if cwd is None else Path(cwd)]
    if environ.get(EXECUTION_ROOT_VARIABLE):
        roots.append(Path(environ[EXECUTION_ROOT_VARIABLE]))
    roots = [root.resolve() for root in roots]
    if any(origin == root / "decisionlift" for root in roots):
        return None
    return (f"decisionlift was imported from {origin}, not from the job checkout "
            f"({', '.join(str(r) for r in roots)}); run from the checkout or its execution source")


def require_import_origin() -> None:
    """Fail loudly when `decisionlift` does not come from the job's checkout."""
    failure = import_origin_failure()
    if failure:
        raise RuntimeError(failure)


def check_if_present():
    from decisionlift.platform.vsc import freeze

    if on_cluster():  # Every VSC job passes here before scientific work.
        require_import_origin()
    return freeze.check_if_present()


def storage_policy_failures(cluster: str | None = None) -> list[str]:
    from decisionlift.platform.vsc import preflight

    return preflight.storage_policy_failures(cluster)


def validate_accelerator():
    from decisionlift.platform.vsc import scheduling

    return scheduling.reject_a100_allocation()


reject_a100_allocation = validate_accelerator


def require_cpu_staging():
    from decisionlift.platform.vsc import scheduling

    return scheduling.require_cpu_staging()


def cpu_cluster() -> str:
    from decisionlift.platform.vsc import scheduling

    return scheduling.cpu_cluster()


def active_identity():
    from decisionlift.platform.vsc import containers

    return containers.active_identity()


def current_identity():
    from decisionlift.platform.vsc import evidence

    return evidence.current_identity()


def staging_environment(root):
    from decisionlift.platform.vsc import scratch_stage

    return scratch_stage.staging_environment(root)


def representation_inputs():
    """Mindwell reads immutable representations directly from its native PROJECT allocation."""
    from contextlib import nullcontext

    from decisionlift.core.utils import paths

    root = paths.durable_project_override()
    if os.environ.get("SLURM_CLUSTER_NAME") == "mindwell" and supports_publication_root(root):
        return staging_environment(root / paths.PROJECT_NAME)
    return nullcontext()


def control_runtime_marker() -> str:
    from decisionlift.platform.vsc import control_runtime

    return control_runtime.MARKER


def require_export_allocation(study: str) -> None:
    """Exports read complete PROJECT stores, so they run only inside a Mindwell CPU job."""
    from decisionlift.core.utils import paths

    if (
        not paths.on_cluster()
        or os.environ.get("SLURM_CLUSTER_NAME") != "mindwell"
        or not os.environ.get("SLURM_JOB_ID")
        or not paths.native_gpfs_project(paths.durable_project_override())
        or paths.staging_root() != paths.durable_project_override()
    ):
        raise RuntimeError(
            f"Build the {study} export on a Mindwell CPU allocation reading native GPFS PROJECT"
        )


def predictor_checkpoint(value):
    """Resolve relative pins, rebasing only approved durable pins on Mindwell."""
    from decisionlift.core.utils import paths

    source = Path(value)
    active = paths.checkpoints_dir()
    if os.environ.get("SLURM_CLUSTER_NAME") != "mindwell":
        return source if source.is_absolute() else active / source

    active = active.resolve()
    authority = paths.durable_project_override() or paths.staging_root()
    native_durable = supports_publication_root(authority)
    durable = (
        authority
        / "DecisionLift"
        / "checkpoints"
    ).resolve()
    if active.is_relative_to(durable) and not native_durable:
        raise ValueError("Mindwell predictor assets need their native staged checkpoint tree")
    if source.is_absolute():
        source = source.resolve()
        if source.is_relative_to(active):
            result = source
        elif source.is_relative_to(durable):
            result = active / source.relative_to(durable)
        else:
            raise ValueError("Predictor asset is outside the approved native/durable checkpoints")
    else:
        result = active / source
    result = result.resolve()
    if not result.is_relative_to(active):
        raise ValueError("Predictor asset escapes the native staged checkpoint tree")
    return result


def publisher_checkpoint(value):
    """Keep existing local publisher arguments, but require a local asset on Mindwell."""
    if os.environ.get("SLURM_CLUSTER_NAME") != "mindwell":
        return value
    result = predictor_checkpoint(value)
    if not result.exists():
        raise ValueError("Native predictor checkpoint is missing; stage it on CPU first")
    return str(result)


def require_training_allocation(provider: str, runtime: dict) -> str:
    context = job_context()
    if (not runtime.get("container_id") or os.environ.get("DECISIONLIFT_CONTAINER_PROVIDER") != provider
            or not context["job_id"] or context["cluster"] != "mindwell"):
        raise RuntimeError("TAR training requires the reviewed Mindwell allocation")
    return context["job_id"]


def allocation_limits(cluster="mindwell"):
    """CPU and GPU limits for the supported routes, including default memory per core."""
    from decisionlift.core.platform import AllocationLimits

    if cluster == "wice":
        return AllocationLimits(
            cores_per_gpu=16, host_mib_per_gpu=187_200, vram_bytes=80 * 1024**3,
            cpu_node_cores=72, cpu_mib_per_core=3_400, gpu_mib_per_core=11_700,
        )
    if cluster != "mindwell":
        raise ValueError(f"No reviewed allocation limits for {cluster!r}")
    return AllocationLimits(
        cores_per_gpu=24, host_mib_per_gpu=194_400, vram_bytes=192 * 1024**3,
        cpu_node_cores=192, cpu_mib_per_core=4_000, gpu_mib_per_core=8_000,
    )


def reviewed_execution(kind: str, receipt: dict) -> bool:
    if kind == "preflight":
        return receipt.get("execution_site") == "vsc_compute_node"
    if kind == "meaning_swap":
        job = receipt.get("job_id")
        return (receipt.get("cluster") == "mindwell" and receipt.get("partition") == "gpu_b200"
                and isinstance(job, str) and job.isascii() and job.isdigit())
    raise ValueError(f"No reviewed execution policy for {kind!r}")


def job_origin() -> str:
    """The export origin recorded by a Mindwell job (`mindwell:<Slurm job ID>`)."""
    return f"mindwell:{os.environ['SLURM_JOB_ID']}"


#: File-name tag of a validated import from VSC (`transfer`: `<stem>__vsc_<sha12><suffix>`).
IMPORTED_COPY_TAG = r"__vsc_[0-9a-f]{12}"

#: Personal VSC storage paths and the variable each is written as in saved notebook output.
PATH_REDACTIONS = (
    (r"/(?:vsc-hard-mounts/leuven-data|data/leuven)/\d+/vsc\d+(?=/|\b)", "$VSC_DATA"),
    (r"/(?:gpfs1|lustre1)/project/(?:prj|stg)_\d+(?=/|\b)", "$VSC_PROJECT"),
    (r"/(?:gpfs1|lustre1)/scratch/\d+/vsc\d+(?=/|\b)", "$VSC_SCRATCH"),
)


def redact_paths(text: str) -> str:
    import re

    for pattern, variable in PATH_REDACTIONS:
        text = re.sub(pattern, variable, text)
    return text


def executor(kind: str = "batch"):
    """`batch`: Slurm submission (`sbatch --parsable`); `local`: a subprocess on this host.

    The class lives in `cell_executor`, not in a sub-module named `executor`: importing such a
    sub-module would rebind this package attribute and replace the hook by the module.
    """
    from decisionlift.platform.executors import LocalExecutor
    from decisionlift.platform.vsc.cell_executor import SlurmExecutor

    if kind == "batch":
        return SlurmExecutor()
    if kind == "local":
        return LocalExecutor()
    raise ValueError(f"Unknown executor kind: {kind}")
