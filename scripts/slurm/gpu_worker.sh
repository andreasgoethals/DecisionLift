#!/bin/bash -l
# Slurm payload for qualification and one-off B200 workers outside the production DAG.
# The receipt pins this wrapper and both cache helpers even when Slurm spools the script.
set -euo pipefail
umask 077
[[ "$#" -ge 6 && "${SLURM_CLUSTER_NAME:-}" == mindwell && "${SLURM_JOB_PARTITION:-}" == gpu_b200 ]]
bundle="$1"; receipt="$2"; project="$3"; model="$4"; worker="$5"; worker_sha="$6"
shift 6
[[ "$bundle" == /* && "$project" == /* && "$worker" == /* && -f "$worker" ]]
[[ "$receipt" =~ ^[0-9a-f]{64}$ && "$worker_sha" =~ ^[0-9a-f]{64}$ ]]
[[ "$model" =~ ^[a-z][a-z0-9_-]*$ && -d "$project/checkpoints" ]]
(
    cd -- "$bundle"
    actual=$(sha256sum scripts/slurm/gpu_worker.sh scripts/slurm/_runtime_cache.sh \
                         deployments/adapters/vsc/runtime_cache.py | sha256sum)
    [[ "${actual%% *}" == "$receipt" ]] || { echo "Cache launcher receipt changed" >&2; exit 2; }
)
[[ "$(sha256sum -- "$worker" | cut -d' ' -f1)" == "$worker_sha" ]]
unset HF_TOKEN GITHUB_TOKEN TYPESAFE_API_KEY JEV_API_KEY HUGGING_FACE_HUB_TOKEN WANDB_API_KEY
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export DECISIONLIFT_RUNTIME_PROFILE=blackwell-cu130 SLURM_EXPORT_ENV=ALL
source "$bundle/scripts/slurm/_runtime_cache.sh"
decisionlift_route_caches "$project/checkpoints"
image="$project/containers/blackwell-cu130/$model"
control="$project/containers/control-v1"
[[ -x "$image/bin/python" && -x "$control/bin/python" ]]
decisionlift_image_envs "$control" "$image"
export DECISIONLIFT_PYTHON="$image/bin/python" DECISIONLIFT_MONITOR_PYTHON="$control/bin/python"
export APPTAINER_NV=1 SINGULARITY_NV=1
export TMPDIR="$decisionlift_cache_path/tmp"
mkdir -p -- "$TMPDIR"
export APPTAINERENV_TMPDIR="$TMPDIR"
printf 'DecisionLift GPU worker %s | launcher %s | image %s | private cache %s\n' \
    "$worker_sha" "$receipt" "$model" "$decisionlift_cache_path"
# The parent owns cleanup even if a server worker installs its own EXIT trap.
case "$worker" in
    *.py) "$DECISIONLIFT_PYTHON" -Bu "$worker" "$@" ;;
    *.sh) /bin/bash -- "$worker" "$@" ;;
    *) echo "Expected a reviewed Bash or Python worker" >&2; exit 2 ;;
esac
