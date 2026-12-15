#!/bin/bash -l
#SBATCH --job-name=decisionlift-A3-geometry-export
#SBATCH --clusters=mindwell
#SBATCH --account=lp_verbekelab
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
# The export combines compact geometry summaries without loading the input stores.
# Two Granite Rapids cores provide 8,000 MiB for the serial collector and its runtime.
#SBATCH --cpus-per-task=2
#SBATCH --time=02:00:00
#SBATCH --output="output/A/A3/logs/%x_%j.log"
#SBATCH --error="output/A/A3/logs/%x_%j.log"
set -euo pipefail
source "${DECISIONLIFT_EXECUTION_ROOT:-${VSC_DATA:?}/DecisionLift}/scripts/slurm/_execution_checkout.sh"
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_DURABLE_ROOT:?}"
export DECISIONLIFT_CONDA_ENV=DecisionLift PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source scripts/activate_conda.sh
"${DECISIONLIFT_PYTHON:?}" -m decisionlift.evaluations.A.geometry_export "$@"
