"""A generic Slurm platform: local storage semantics, `sbatch` submission.

Select it with `DECISIONLIFT_PLATFORM=slurm` on any Slurm cluster with a shared file system.
Storage, accelerator and container hooks are those of `decisionlift.platform.local` (outputs
under the working directory or `DECISIONLIFT_DURABLE_ROOT`; no tiers, no sealed images). Only
execution differs: `executor("batch")` submits each cell with `sbatch --wrap`, and records name
the Slurm job. Optional site defaults: `DECISIONLIFT_SLURM_ACCOUNT`, `DECISIONLIFT_SLURM_PARTITION`
and `DECISIONLIFT_SLURM_CLUSTERS`.

A site with storage tiers, accelerator policy or sealed containers writes its own adapter on
the same hooks; `decisionlift.platform.vsc` is the worked example (see README.md here).
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from pathlib import Path

from decisionlift.platform.local import (  # noqa: F401  (hooks shared with one machine)
    active_identity,
    check_if_present,
    configured_root,
    control_runtime_marker,
    cpu_cluster,
    current_identity,
    data_root,
    on_cluster,
    redact_paths,
    reject_a100_allocation,
    require_cpu_staging,
    require_export_allocation,
    scratch_root,
    staging_environment,
    storage_policy_failures,
    supports_publication_root,
    validate_accelerator,
)


def job_context() -> dict:
    """Scheduler identity of the current process (both None outside a Slurm job)."""
    return {"cluster": os.environ.get("SLURM_CLUSTER_NAME"), "job_id": os.environ.get("SLURM_JOB_ID")}


def allocated_cpus() -> int | None:
    """CPUs Slurm allocated to each task of the current job (None outside a job)."""
    value = os.environ.get("SLURM_CPUS_PER_TASK", "")
    return int(value) if value.isdigit() and int(value) > 0 else None


def job_origin() -> str:
    context = job_context()
    if not context["job_id"]:
        from decisionlift.platform.local import job_origin as local_origin

        return local_origin()
    return f"{context['cluster'] or 'slurm'}:{context['job_id']}"


def log_directory() -> Path:
    """Where cell job logs go: the study's framework-results logs, else `<outputs>/logs`."""
    from decisionlift.core.utils import paths

    layout = paths.layout()
    if any(e.id == "framework_results" for e in layout.entries):
        return paths.outputs_dir() / layout.entry("framework_results").path / "logs"
    return paths.outputs_dir() / "logs"


class SlurmExecutor:
    """`sbatch --parsable` with explicit resources; returns `<job id>[;<cluster>]`."""

    name = "slurm"

    def default_resources(self) -> dict:
        found = {"account": os.environ.get("DECISIONLIFT_SLURM_ACCOUNT"),
                 "partition": os.environ.get("DECISIONLIFT_SLURM_PARTITION"),
                 "clusters": os.environ.get("DECISIONLIFT_SLURM_CLUSTERS")}
        return {k: v for k, v in found.items() if v}

    def cell_job(self, command, name):
        """One suite cell as a wrapped batch command in the submitting environment."""
        if list(command[1:3]) != ["-m", "decisionlift"]:
            raise ValueError("A suite cell must invoke the DecisionLift CLI")
        log = log_directory() / "%x_%j.log"
        resources = {**self.default_resources(), "job_name": name, "output": str(log), "error": str(log),
                     "wrap": shlex.join(str(part) for part in command)}
        return [], resources

    def command(self, command, *, resources=None, dependencies=None):
        resources = dict(resources or {})
        ids = []
        if dependencies:
            cluster = resources.get("clusters")
            for receipt in dependencies:
                job, _, origin = str(receipt).partition(";")
                if origin and cluster is None and re.fullmatch(r"[A-Za-z0-9_-]+", origin):
                    cluster = resources["clusters"] = origin
                if not re.fullmatch(r"[0-9]+(?:_[0-9]+)?", job) or (origin and origin != cluster):
                    raise ValueError(f"Expected a Slurm dependency on the selected cluster: {receipt}")
                ids.append(job)
        flags = ["sbatch", "--parsable"]
        for key, value in sorted(resources.items()):
            if value is None or value is False:
                continue
            flags.append(f"--{key.replace('_', '-')}" + ("" if value is True else f"={value}"))
        if ids:
            flags.append("--dependency=afterok:" + ":".join(ids))
        return [*flags, *command]

    def submit(self, command, *, resources=None, dependencies=None):
        from decisionlift.core.utils import paths

        for key in ("output", "error"):
            if (value := (resources or {}).get(key)) is not None:
                (paths.REPO_ROOT / Path(value)).parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(self.command(command, resources=resources, dependencies=dependencies),
                                cwd=paths.REPO_ROOT, capture_output=True, text=True, check=False)
        receipt = result.stdout.strip()
        if result.returncode != 0 or not re.fullmatch(r"\d+(;[A-Za-z0-9_-]+)?", receipt):
            raise RuntimeError("Ambiguous or failed sbatch receipt; inspect Slurm before any retry")
        return receipt


def executor(kind: str = "batch"):
    """`batch`: `sbatch` submission; `local`: a subprocess on this host."""
    from decisionlift.platform.executors import LocalExecutor

    if kind == "batch":
        return SlurmExecutor()
    if kind == "local":
        return LocalExecutor()
    raise ValueError(f"Unknown executor kind: {kind}")
