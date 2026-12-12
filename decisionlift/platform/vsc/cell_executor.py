"""Submit qualified jobs to the VSC Slurm scheduler (the generic `sbatch` executor plus the VSC cell runner)."""

import os
from pathlib import Path

from decisionlift.core.utils import paths
from decisionlift.platform import slurm


class SlurmExecutor(slurm.SlurmExecutor):
    """`sbatch --parsable` with explicit resources; returns `<job id>[;<cluster>]`.

    Cells run in the sealed native CPU image through `scripts/slurm/framework_cell.slurm` on Mindwell.
    """

    def cell_job(self, command, name):
        """Pass plugin cell arguments to the native CPU image at execution time."""
        if list(command[1:3]) != ["-m", "decisionlift"]:
            raise ValueError("A suite cell must invoke the DecisionLift CLI")
        script = paths.REPO_ROOT / "scripts" / "slurm" / "framework_cell.slurm"
        if not script.is_file():
            script = Path(__file__).parent / "_scripts" / script.name
            if not script.is_file():
                raise FileNotFoundError("The VSC cell runner is missing from this installation")
        log = slurm.log_directory() / "%x_%j.log"
        resources = {"clusters": "mindwell", "job_name": name, "output": str(log), "error": str(log)}
        if account := os.environ.get("DECISIONLIFT_SLURM_ACCOUNT"):
            resources["account"] = account
        return [str(script), *command[3:]], resources
