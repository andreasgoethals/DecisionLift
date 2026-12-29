#!/bin/bash
# Recreate the recorded CPU dependencies; no populated environment is relocated.
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Use a CPU Slurm build allocation.' >&2; exit 2; }
source "${DECISIONLIFT_EXECUTION_ROOT:-${VSC_DATA:?}/DecisionLift}/scripts/slurm/_execution_checkout.sh"
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_DURABLE_ROOT:?Select the allocated durable PROJECT root}"
# Bootstrap builds have no control image yet. Route their caches before invoking Python.
if ! declare -F decisionlift_route_caches >/dev/null; then
    source scripts/slurm/_runtime_cache.sh
fi
control_parent="$DECISIONLIFT_DURABLE_ROOT/DecisionLift/containers"
if [[ -n "${DECISIONLIFT_BUILD_PYTHON:-}" ]]; then
    control_python="$DECISIONLIFT_BUILD_PYTHON"
elif [[ -f "$control_parent/control.active.json" ]]; then
    export DECISIONLIFT_CONDA_ENV=DecisionLift
    source scripts/activate_control.sh "$control_parent/control-v1"
    control_python="${DECISIONLIFT_PYTHON:?}"
else
    control_python="$(command -v python3)"
fi
"$control_python" -c 'from decisionlift.core.utils.config import load_yaml; load_yaml("0/control_runtime")' || {
    echo 'Choose a build Python with the project control dependencies using DECISIONLIFT_BUILD_PYTHON.' >&2; exit 2; }
source scripts/check_container_tools.sh
if [[ -n "${DECISIONLIFT_CONTROL_IMAGE:-}" ]]; then
    DECISIONLIFT_BUILD_PYTHON="$control_python"
    source scripts/container_build_path.sh
fi
control_repo="$PWD"
control_name="${DECISIONLIFT_CONTROL_BUILD_NAME:-control-v1}"
[[ "$control_name" =~ ^control-v1(-[a-zA-Z0-9_-]+)?$ ]] || { echo 'Invalid control image name.' >&2; exit 2; }
control_dest="$control_parent/$control_name"
[[ ! -e "$control_dest" && ! -L "$control_dest" ]] || { echo 'Control destination exists; inspect before rebuilding.' >&2; exit 2; }
control_work="$(mktemp -d "${VSC_SCRATCH_GPFS1:?Mindwell requires native GPFS scratch}/decisionlift-control-build-XXXXXX")"
# The output image and its seal live outside this private, per-attempt scratch directory.
readonly control_work
cleanup_build_scratch() {
    local work="$control_work"
    [[ -d "$work" && ! -L "$work" && "$work" == "$VSC_SCRATCH_GPFS1/decisionlift-control-build-"?????? ]] || return 0
    rm -rf --one-file-system -- "$work" || echo "Could not remove scratch at $work" >&2
}
trap 'build_rc=$?; cleanup_build_scratch; decisionlift_cleanup_runtime_cache "$build_rc"' EXIT
export APPTAINER_TMPDIR="$control_work/apptainer-tmp" APPTAINER_CACHEDIR="$control_work/apptainer-cache"
export CONDA_PKGS_DIRS="$control_work/conda-packages"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
control_wrapper="$(dirname "$(dirname "$(readlink -f "$(command -v conda-containerize)")")")"
control_config="${CW_GLOBAL_YAML:-$control_wrapper/default_config}"
if [[ -d "$control_config" ]]; then control_config="$control_config/config.yaml"; fi
cp -R "$control_wrapper" "$control_work/wrapper"
"$control_python" - "$control_work" "$control_repo" "$control_config" <<'PY'
import shlex,sys,yaml,shutil
from pathlib import Path
from decisionlift.platform.vsc.container_templates import explicit_conda_prefix,pinned_miniforge
from decisionlift.core.utils.config import load_yaml
work,repo,site=map(Path,sys.argv[1:]); cfg=load_yaml('0/control_runtime')
settings=yaml.safe_load(site.read_text(encoding="utf-8"))
settings.setdefault('force',{}).update(build_tmpdir_base=str(work),workdir=str(work),share_container=False,
    max_num_cpus=4,num_cpus=4,sqfs_options='-noappend -mem 2G -processors 4',singularity_executable_path=shutil.which('apptainer'))
(work/'site.yaml').write_text(yaml.safe_dump(settings), encoding="utf-8")
(work/'environment.yaml').write_text(yaml.safe_dump(dict(channels=['conda-forge'],dependencies=['python='+cfg['python'],'pip'])), encoding="utf-8")
(work/'requirements.txt').write_text('\n'.join(k+'=='+v for k,v in cfg['packages'].items())+'\n', encoding="utf-8")
q=shlex.quote
(work/'post_install.sh').write_text('set -euo pipefail\nexport PYTHONNOUSERSITE=1\n'
    +'python -m pip install -r '+q(str(work/'requirements.txt'))+'\n'
    +'python -m pip install --no-deps -e '+q(str(repo))+'\npython -m pip check\n', encoding="utf-8")
template=work/'wrapper/templates/conda.sh'
template.write_text(pinned_miniforge(explicit_conda_prefix(template.read_text(encoding="utf-8"))), encoding="utf-8")
alias=work/'wrapper/frontends/conda-containerize'; alias.unlink(missing_ok=True); alias.symlink_to('containerize')
PY
export CW_GLOBAL_YAML="$control_work/site.yaml"
cd "$control_work"
bash "$control_work/wrapper/frontends/conda-containerize" new --prefix "$control_dest" --pre-install "$control_repo/scripts/container_conda_pre_install.sh" --post-install "$control_work/post_install.sh" "$control_work/environment.yaml"
cd "$control_repo"
"$control_python" -m decisionlift.platform.vsc.control_runtime seal "$control_dest"
printf 'CPU image built and sealed at %s.\n' "$control_dest"
