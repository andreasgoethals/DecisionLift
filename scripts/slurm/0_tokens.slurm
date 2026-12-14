#!/bin/bash -l
# Submit from $VSC_DATA/DecisionLift after decisionlift.platform.vsc.setup and tokenizer staging.
#SBATCH --job-name=decisionlift-exp0-tokens
#SBATCH --account=lp_verbekelab
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output="output/general/0/logs/%x_%j.log"
#SBATCH --error="output/general/0/logs/%x_%j.log"
set -euo pipefail
source "${DECISIONLIFT_EXECUTION_ROOT:-${VSC_DATA:?}/DecisionLift}/scripts/slurm/_execution_checkout.sh"
export DECISIONLIFT_PHASE=0
export DECISIONLIFT_CONDA_ENV=DecisionLift
export DECISIONLIFT_STAGING_ROOT="${1:-${DECISIONLIFT_DURABLE_ROOT:-${DECISIONLIFT_PROJECT_ROOT:-${VSC_PROJECT_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}}}}"
source scripts/slurm/_activate_env.sh
# New adapters use the same sealed image for the token counter and inference.
# Preserve the audited counter environment of the original providers.
if [[ -n "${2:-}" ]]; then
    counter_env="$(python -m decisionlift.platform.vsc.runtime_profiles --token-runtime --provider "$2")"
    if [[ "$counter_env" != DecisionLift ]]; then
        [[ "$counter_env" == "$2" ]] || { echo 'Unexpected token runtime.' >&2; exit 2; }
        export DECISIONLIFT_CONDA_ENV="$counter_env"
        export DECISIONLIFT_RUNTIME_PROFILE=blackwell-cu130
        source scripts/activate_runtime.sh
    fi
fi

if [[ "${3:-}" == prepare ]]; then
    python -m decisionlift.features.extraction.token_shards --provider "${2:?}" --prepare
elif [[ "${3:-}" == merge ]]; then
    python -m decisionlift.features.extraction.token_shards --provider "${2:?}" --shards "${4:?}" --merge
elif [[ -n "${3:-}" ]]; then
    python -m decisionlift.features.extraction.token_shards --provider "${2:?}" --index "$3" --shards "${4:?}"
elif [[ -n "${2:-}" ]]; then
    python -m decisionlift.features.extraction.token_audit --provider "$2" --independent
else
    python -m decisionlift.features.extraction.token_audit
fi
