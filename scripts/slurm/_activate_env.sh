#!/bin/bash
# Activate the verified runtime and enforce allocation, storage and frozen-source checks.
set -euo pipefail
case "${SLURM_JOB_PARTITION:-}" in
    gpu|gpu_a100*)
        echo 'A100 allocations are disabled for DecisionLift. Use Mindwell gpu_b200.' >&2
        exit 2
        ;;
esac
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
decisionlift_set_threads() {
    export OMP_NUM_THREADS="$1" MKL_NUM_THREADS="$1" OPENBLAS_NUM_THREADS="$1"
    export NUMEXPR_NUM_THREADS="$1" BLIS_NUM_THREADS="$1"
}
export OMP_MAX_ACTIVE_LEVELS=1
decisionlift_args=()
decisionlift_lines=1
if [[ "${1:-}" == --benchmark-array ]]; then
    decisionlift_args=("$@")
    decisionlift_lines=3
    decisionlift_set_threads 1  # Only validation runs until the manifest is verified.
else
    decisionlift_set_threads "${SLURM_CPUS_PER_TASK:-1}"
fi
source scripts/slurm/_runtime_cache.sh
source scripts/activate_b200_storage.sh
source scripts/activate_runtime.sh
decisionlift_route_caches
# Validate the allocation, storage, freeze and optional array item before
# selecting persistent weights. Parse literal lines from one image startup, never eval.
decisionlift_env="$("${DECISIONLIFT_PYTHON:?}" -m decisionlift.platform.vsc.job_environment "${decisionlift_args[@]}")" || return
mapfile -t decisionlift_paths <<< "$decisionlift_env"
[[ "${decisionlift_paths[0]}" == /* && ${#decisionlift_paths[@]} == "$decisionlift_lines" ]] || {
    echo 'Unexpected job environment output' >&2
    return 2
}
if (( ${#decisionlift_args[@]} )); then
    export DECISIONLIFT_PUBLISH_DATASET="${decisionlift_paths[1]:?}"
    # NumPy may initialise its thread pool at import. Set the reviewed
    # per-worker count before launching even a single-worker model process.
    decisionlift_set_threads "${decisionlift_paths[2]:?}"
fi
decisionlift_route_caches "${decisionlift_paths[0]}"
source scripts/slurm/_limix_cache.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export SLURM_EXPORT_ENV=ALL  # Propagate the prepared job environment to srun workers.
