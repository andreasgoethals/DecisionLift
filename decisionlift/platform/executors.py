"""Executors behind `decisionlift.core.platform.executor`: Slurm on VSC, a subprocess locally.

Both only run what they are given. Submission authority, scheduling policy and receipts stay
with the callers (feature admission, benchmark job plans); an ambiguous Slurm response is an
error, never a reason to resubmit.
"""

from __future__ import annotations

import subprocess
import uuid

from decisionlift.core.utils import paths
from decisionlift.platform.vsc.executor import SlurmExecutor as SlurmExecutor


class LocalExecutor:
    """Run a command to completion on this host; returns a local run identifier."""

    name = "local"

    def submit(self, command, *, resources=None, dependencies=None):
        if dependencies:
            raise ValueError("Local execution runs commands in order; it has no dependency graph")
        subprocess.run(command, cwd=paths.REPO_ROOT, check=True)
        return f"local-{uuid.uuid4().hex}"
