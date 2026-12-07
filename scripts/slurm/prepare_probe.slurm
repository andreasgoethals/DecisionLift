#!/bin/bash -l
# B3: prepare cross-fitted label-trained classifier features for one dataset/encoder
# (both views, five outer folds) before the predictor jobs that read them.
#SBATCH --job-name=decisionlift-prepare-probe
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Retain 32 GB for large embeddings while limiting BLAS contention in the solver.
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000M
#SBATCH --time=48:00:00
#SBATCH --array=0-4
#SBATCH --output="output/B/B3/logs/%x_%j.log"
#SBATCH --error="output/B/B3/logs/%x_%j.log"
set -euo pipefail
source "${DECISIONLIFT_EXECUTION_ROOT:-${VSC_DATA:?}/DecisionLift}/scripts/slurm/_execution_checkout.sh"
export DECISIONLIFT_PHASE=B3
export DECISIONLIFT_CONDA_ENV=DecisionLift
export DECISIONLIFT_STAGING_ROOT="${3:-${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
source scripts/slurm/_activate_env.sh
threads="${SLURM_CPUS_PER_TASK:-4}"
if ((threads > 4)); then threads=4; fi
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
export BLIS_NUM_THREADS="$threads" NUMEXPR_NUM_THREADS="$threads"
fold_args=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then fold_args=(--fold "$SLURM_ARRAY_TASK_ID"); fi
"${DECISIONLIFT_PYTHON:?}" -u -m decisionlift.evaluations.common.label_probe \
    --dataset "${1:?Pass dataset ID}" --encoder "${2:?Pass encoder ID}" \
    "${fold_args[@]}" --progress
