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
source scripts/activate_b200_storage.sh
source scripts/activate_runtime.sh
# Validate the allocation, storage, freeze and optional array item before
# creating caches. Use one image startup and parse literal lines, never eval.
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
# Rebuildable compiler/plot caches use the allocation's native scratch, not a
# cross-mounted generic VSC_SCRATCH or persistent PROJECT fallback.
decisionlift_runtime_cache="$(pwd -P)/deployments/adapters/vsc/runtime_cache.py"
readonly decisionlift_runtime_cache
XDG_CACHE_HOME="$(/usr/bin/python3 -I "$decisionlift_runtime_cache" create)"
export XDG_CACHE_HOME
readonly decisionlift_cache_path="$XDG_CACHE_HOME"
decisionlift_cleanup_runtime_cache() {
    local result=$?
    trap - EXIT
    if ! /usr/bin/python3 -I "$decisionlift_runtime_cache" cleanup "$decisionlift_cache_path"; then
        if [[ "$result" == 0 ]]; then result=1; fi
    fi
    exit "$result"
}
trap decisionlift_cleanup_runtime_cache EXIT
source scripts/slurm/_limix_cache.sh
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
# Every model's durable weights belong on project storage, including HF/Torch downloads.
export TORCH_HOME="${decisionlift_paths[0]}/torch"
export HF_HOME="${decisionlift_paths[0]}/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export TABPFN_MODEL_CACHE_DIR="${decisionlift_paths[0]}/tabpfn"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/nv"
# Transformers' generated remote-code modules are disposable per-job imports,
# not model weights. Keep concurrent writers outside shared PROJECT assets.
export HF_MODULES_CACHE="$XDG_CACHE_HOME/hf_modules"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export SLURM_EXPORT_ENV=ALL  # Propagate the prepared job environment to srun workers.
