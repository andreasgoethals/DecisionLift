"""Allocation metadata shared by the generic scheduler and site adapters."""

import os


def job_partition():
    return os.environ.get("SLURM_JOB_PARTITION")


def temporary_directory():
    return os.environ.get("SLURM_TMPDIR") or os.environ.get("TMPDIR")


def job_context() -> dict:
    """Scheduler identity of the current process (both None outside a Slurm job)."""
    return {"cluster": os.environ.get("SLURM_CLUSTER_NAME"), "job_id": os.environ.get("SLURM_JOB_ID")}


def allocated_cpus() -> int | None:
    """CPUs Slurm allocated to each task of the current job (None outside a job)."""
    value = os.environ.get("SLURM_CPUS_PER_TASK")
    if value is None:
        return None
    if not value.isdigit() or int(value) < 1:
        raise ValueError("SLURM_CPUS_PER_TASK must be a positive integer")
    return int(value)
