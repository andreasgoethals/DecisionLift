#!/bin/bash -l
#SBATCH --job-name=decisionlift-control-test
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --output="output/general/0/logs/%x_%j.log"
#SBATCH --error="output/general/0/logs/%x_%j.log"
set -euo pipefail
source "${DECISIONLIFT_EXECUTION_ROOT:-${VSC_DATA:?}/DecisionLift}/scripts/slurm/_execution_checkout.sh"
export DECISIONLIFT_CONTROL_TEST=1 DECISIONLIFT_CONTROL_LEGACY=0 DECISIONLIFT_CONDA_ENV=DecisionLift DECISIONLIFT_PHASE=0
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}"
source scripts/slurm/_activate_env.sh
control_status=0
python -m decisionlift.platform.vsc.control_runtime test || control_status=1
python -m decisionlift.platform.vsc.storage_contracts --execute || control_status=1
python -m decisionlift.platform.vsc.preflight --verify-data --tests || control_status=1
exit "$control_status"
