#!/bin/bash
# Source once per Slurm entry point, before activation or the first container.
# Route disposable caches through the owned leaf. Model files stay on PROJECT.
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

decisionlift_route_caches() {
    local leaf="$decisionlift_cache_path" name
    export XDG_CACHE_HOME="$leaf" PIP_CACHE_DIR="$leaf/pip" MPLCONFIGDIR="$leaf/matplotlib"
    export CUDA_CACHE_PATH="$leaf/nv" TRITON_CACHE_DIR="$leaf/triton"
    export TORCHINDUCTOR_CACHE_DIR="$leaf/inductor" TORCH_EXTENSIONS_DIR="$leaf/extensions"
    export HF_MODULES_CACHE="$leaf/hf_modules" HF_XET_CACHE="$leaf/xet" HF_DATASETS_CACHE="$leaf/datasets"
    if [[ -n "${1:-}" ]]; then
        export TORCH_HOME="$1/torch" HF_HOME="$1/huggingface" TABPFN_MODEL_CACHE_DIR="$1/tabpfn"
        export HF_HUB_CACHE="$HF_HOME/hub"
    else
        export TORCH_HOME="$leaf/torch" HF_HOME="$leaf/hf" HF_HUB_CACHE="$leaf/hf/hub"
    fi
    # TykkY launches another process. Repeat the explicit values for --cleanenv.
    for name in XDG_CACHE_HOME PIP_CACHE_DIR MPLCONFIGDIR CUDA_CACHE_PATH TRITON_CACHE_DIR \
                TORCHINDUCTOR_CACHE_DIR TORCH_EXTENSIONS_DIR HF_MODULES_CACHE HF_XET_CACHE \
                HF_DATASETS_CACHE TORCH_HOME HF_HOME HF_HUB_CACHE TABPFN_MODEL_CACHE_DIR; do
        if [[ -n "${!name:-}" ]]; then export "APPTAINERENV_${name}=${!name}"; fi
    done
}
decisionlift_route_caches

# TykkY invokes "conda activate env1". The owner's host .condarc also names
# a DATA env1. Prepend only the verified image prefixes (one is visible per
# container), including the CPU monitor when launching a model from its shell.
decisionlift_image_envs() {
    local image link prefix dirs=""
    for image in "$@"; do
        [[ -n "$image" ]] || continue
        link="$(readlink -- "$image/_bin/python")" || return 2
        # Early virtualenv images mount a sealed filesystem at its original
        # prefix. There is no Conda activation in those two legacy launchers.
        if [[ "${DECISIONLIFT_RUNTIME_PROFILE:-}" == legacy-cu126 &&
              -f "$image/retired_source.json" &&
              "$link" =~ ^/.+/JEVPFN/environments/(cloudflare|intern)/bin/python$ ]]; then
            continue
        fi
        if [[ ! "$link" =~ ^(/LOCAL_TYKKY_[[:alnum:]_]+/miniforge/envs)/env1/bin/+python([0-9.]+)?$ ]]; then
            echo "Unrecognised sealed interpreter target" >&2
            return 2
        fi
        prefix="${BASH_REMATCH[1]}"
        dirs="${dirs:+$dirs:}$prefix"
    done
    if [[ -z "$dirs" ]]; then
        [[ -n "${link:-}" ]] || return 2
        unset APPTAINERENV_CONDA_ENVS_PATH
        return 0
    fi
    export APPTAINERENV_CONDA_ENVS_PATH="$dirs"
}
