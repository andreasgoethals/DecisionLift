#!/bin/bash -l
# One resumable launcher for all open-weight setup/testing branches; no extraction.
# Preview: bash scripts/test_all.sh
# Run:     bash scripts/test_all.sh --execute --watch
set -euo pipefail
source "${DECISIONLIFT_EXECUTION_ROOT:-${VSC_DATA:?}/DecisionLift}/scripts/slurm/_execution_checkout.sh"
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_STAGING_ROOT:-${DECISIONLIFT_DURABLE_ROOT:?Select the allocated durable PROJECT root}}"
export DECISIONLIFT_RUNTIME_PROFILE=blackwell-cu130
export DECISIONLIFT_CONDA_ENV=DecisionLift
source scripts/activate_conda.sh
exec "${DECISIONLIFT_PYTHON:?}" -u -m decisionlift.platform.vsc.setup_extractors --all "$@"
