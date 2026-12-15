#!/bin/bash -l
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
set -euo pipefail
# Slurm may start with a clean environment. Carry the submitting checkout explicitly.
export DECISIONLIFT_EXECUTION_ROOT="${1:?missing submitting checkout}"
shift
source "${DECISIONLIFT_EXECUTION_ROOT}/scripts/slurm/_execution_checkout.sh"
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_DURABLE_ROOT:?}" DECISIONLIFT_CONDA_ENV=DecisionLift
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source scripts/activate_conda.sh
"${DECISIONLIFT_PYTHON:?}" -m decisionlift.platform.vsc.freeze
exec "${DECISIONLIFT_PYTHON:?}" -m decisionlift "$@"
