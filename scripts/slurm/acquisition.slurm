#!/bin/bash -l
#SBATCH --job-name=decisionlift-b6-replay
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --time=00:45:00

# Run each stage from the same commit-named checkout on Mindwell CPU.
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
: "${DECISIONLIFT_EXECUTION_ROOT:?Select a pinned execution checkout}"
: "${DECISIONLIFT_DURABLE_ROOT:?Select native GPFS PROJECT}"
export DECISIONLIFT_STAGING_ROOT="$DECISIONLIFT_DURABLE_ROOT"
export DECISIONLIFT_RUNTIME_PROFILE=blackwell-cu130
export DECISIONLIFT_CONDA_ENV=DecisionLift
source "$DECISIONLIFT_EXECUTION_ROOT/scripts/slurm/_execution_checkout.sh"
source scripts/activate_conda.sh
stage="${1:?Use qualify, prepare, replay, extend, tables or collect}"
workspace="${2:?Select a private scratch workspace}"
[[ -d "$workspace" && ! -L "$workspace" && -O "$workspace" ]]
[[ "$(realpath -e -- "$workspace")" == "$(realpath -e -- "${VSC_SCRATCH_GPFS1:?}")/"* ]]
[[ "$(git rev-parse HEAD)" == "${DECISIONLIFT_EXECUTION_ROOT##*/}" ]]
[[ -z "$(git status --porcelain --untracked-files=no)" ]]
python_cmd=("${DECISIONLIFT_PYTHON:?}" -B -u)
if [[ "$stage" == qualify ]]; then
    "${python_cmd[@]}" -m decisionlift.platform.vsc.freeze --record
    # Cover all task families and both request layouts before the main grid.
    for index in 5 0 13; do
        "${python_cmd[@]}" -m study.acquisition_study prepare --workspace "$workspace" --index "$index"
    done
    exit 0
fi
"${python_cmd[@]}" -m decisionlift.platform.vsc.freeze
case "$stage" in
    prepare) args=(--index "${SLURM_ARRAY_TASK_ID:?}") ;;
    replay) args=(--index "${SLURM_ARRAY_TASK_ID:?}" --score-workers "${SLURM_CPUS_PER_TASK:-1}") ;;
    extend) stage=replay; args=(--index "${SLURM_ARRAY_TASK_ID:?}" --score-workers "${SLURM_CPUS_PER_TASK:-1}" --extend) ;;
    tables|collect) args=() ;;
    *) echo "Unknown B6 stage" >&2; exit 2 ;;
esac
"${python_cmd[@]}" -m study.acquisition_study "$stage" --workspace "$workspace" "${args[@]}"
