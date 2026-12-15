"""Submit qualified jobs to the VSC Slurm scheduler (the generic `sbatch` executor plus the VSC cell runner)."""

import os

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
            raise FileNotFoundError(f"Missing deployment script {script}")
        log = slurm.log_directory() / "%x_%j.log"
        resources = {"clusters": "mindwell", "job_name": name, "output": str(log), "error": str(log)}
        if account := os.environ.get("DECISIONLIFT_SLURM_ACCOUNT"):
            resources["account"] = account
        return [str(script), str(paths.REPO_ROOT.resolve()), *command[3:]], resources
