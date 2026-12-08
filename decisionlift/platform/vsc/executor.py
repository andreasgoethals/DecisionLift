"""Submit qualified jobs to the VSC Slurm scheduler."""

import os
import re
import subprocess
from pathlib import Path

from decisionlift.core.utils import paths


class SlurmExecutor:
    """`sbatch --parsable` with explicit resources; returns `<job id>[;<cluster>]`."""

    name = "slurm"

    def cell_job(self, command, name):
        """Pass plugin cell arguments to the native CPU image at execution time."""
        if list(command[1:3]) != ["-m", "decisionlift"]:
            raise ValueError("A suite cell must invoke the DecisionLift CLI")
        script = paths.REPO_ROOT / "scripts" / "slurm" / "framework_cell.slurm"
        if not script.is_file():
            script = Path(__file__).parent / "_scripts" / script.name
            if not script.is_file():
                raise FileNotFoundError("The VSC cell runner is missing from this installation")
        log = paths.outputs_dir() / paths.layout().entry("framework_results").path / "logs" / "%x_%j.log"
        resources = {"clusters": "mindwell", "job_name": name, "output": str(log), "error": str(log)}
        if account := os.environ.get("DECISIONLIFT_SLURM_ACCOUNT"):
            resources["account"] = account
        return [str(script), *command[3:]], resources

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
        for key in ("output", "error"):
            if (value := (resources or {}).get(key)) is not None:
                (paths.REPO_ROOT / Path(value)).parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(self.command(command, resources=resources, dependencies=dependencies),
                                cwd=paths.REPO_ROOT, capture_output=True, text=True, check=False)
        receipt = result.stdout.strip()
        if result.returncode != 0 or not re.fullmatch(r"\d+(;[A-Za-z0-9_-]+)?", receipt):
            raise RuntimeError("Ambiguous or failed sbatch receipt; inspect Slurm before any retry")
        return receipt
