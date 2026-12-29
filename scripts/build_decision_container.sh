#!/bin/bash
# Called by the bounded CPU build allocation; scratch holds all unpacked build files.
set -euo pipefail
DECISIONLIFT_BUILD_PROVIDER="${1:?Pass a selected decision provider or reviewed predictor runtime}"
DECISIONLIFT_BUILD_MODE="${2:-wrap}"
export DECISIONLIFT_RUNTIME_PROFILE="${DECISIONLIFT_RUNTIME_PROFILE:-legacy-cu126}"
case "$DECISIONLIFT_RUNTIME_PROFILE" in
    legacy-cu126) DECISIONLIFT_TORCH_INDEX=https://download.pytorch.org/whl/cu126 ;;
    blackwell-cu130)
        DECISIONLIFT_TORCH_INDEX=https://download.pytorch.org/whl/cu130
        ;;
    *) echo 'Unknown runtime profile.' >&2; exit 2 ;;
esac
case "$DECISIONLIFT_BUILD_MODE" in wrap|new) ;; *) echo 'Mode must be wrap or new.' >&2; exit 2 ;; esac
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Build in a compute allocation.' >&2; exit 2; }
DECISIONLIFT_BUILD_REPO="${VSC_DATA:?}/DecisionLift"
# Install the reviewed package from its permanent, commit-pinned DATA checkout.
source "${DECISIONLIFT_EXECUTION_ROOT:-$DECISIONLIFT_BUILD_REPO}/scripts/slurm/_execution_checkout.sh"
DECISIONLIFT_PACKAGE_REPO="$PWD"
export DECISIONLIFT_STAGING_ROOT="${DECISIONLIFT_STAGING_ROOT:-${DECISIONLIFT_PROJECT_ROOT:?Select the allocated durable PROJECT root}}"
export DECISIONLIFT_CONDA_ENV=DecisionLift
cd "$DECISIONLIFT_BUILD_REPO"
source "$DECISIONLIFT_PACKAGE_REPO/scripts/activate_conda.sh"
declare -F decisionlift_cleanup_runtime_cache >/dev/null || { echo 'Missing owned Slurm cache.' >&2; exit 2; }
DECISIONLIFT_BUILD_PYTHON="${DECISIONLIFT_PYTHON:?}"
source scripts/check_container_tools.sh
# Tykky refuses another image's bin directory in its host PATH. Keep the
# verified controller by absolute path for helper calls, not as the build shell.
source scripts/container_build_path.sh
"$DECISIONLIFT_BUILD_PYTHON" -c 'from decisionlift.platform.vsc.freeze import check_if_present; assert not check_if_present()["frozen"], "Runtime builds belong before the final frozen validation"'
# The guard applies to the deployment checkout. The registry, build inputs
# and final seal must all come from the selected execution checkout.
cd "$DECISIONLIFT_PACKAGE_REPO"
DECISIONLIFT_BUILD_DECISION="$("$DECISIONLIFT_BUILD_PYTHON" - "$DECISIONLIFT_BUILD_PROVIDER" <<'PY'
import sys
from pathlib import Path
from decisionlift.core.utils import paths
from decisionlift.platform.vsc.freeze import receipt_path
from decisionlift.platform.vsc.runtime_profiles import checked_image_recipe
if not paths.REPO_ROOT.samefile(Path.cwd()):
    raise ValueError("Build controller imported a different DecisionLift checkout")
if receipt_path().exists():
    raise ValueError("Runtime builds require an unfrozen execution checkout")
print(int(checked_image_recipe(sys.argv[1], Path.cwd())["decision"]))
PY
)"
if [[ "$DECISIONLIFT_BUILD_DECISION" == 1 ]]; then
    "$DECISIONLIFT_BUILD_PYTHON" -c 'import sys; from decisionlift.features.extraction.checkpoints import verify_checkpoint; verify_checkpoint(sys.argv[1]); print("Pinned checkpoint verified")' "$DECISIONLIFT_BUILD_PROVIDER"
fi
if [[ "$DECISIONLIFT_BUILD_MODE" == wrap && "$DECISIONLIFT_RUNTIME_PROFILE" == blackwell-cu130 ]]; then
    "$DECISIONLIFT_BUILD_PYTHON" - "$DECISIONLIFT_BUILD_PROVIDER" <<'PY'
import sys
from decisionlift.platform.vsc.containers import native_dir, probe
from decisionlift.platform.vsc.runtime_profiles import validate_build
validate_build(probe(native_dir(sys.argv[1])/'bin/python'))
print('Reviewed native source has a CUDA 13.0 build; legacy cu126 cannot be wrapped as Blackwell')
PY
fi
DECISIONLIFT_BUILD_DEST="$("$DECISIONLIFT_BUILD_PYTHON" -c 'import sys; from decisionlift.platform.vsc.containers import container_dir; print(container_dir(sys.argv[1]))' "$DECISIONLIFT_BUILD_PROVIDER")"
if [[ -d "$DECISIONLIFT_BUILD_DEST" && ! -L "$DECISIONLIFT_BUILD_DEST" ]]; then
    rmdir -- "$DECISIONLIFT_BUILD_DEST" 2>/dev/null || true  # Only an empty failed-build directory.
fi
[[ ! -e "$DECISIONLIFT_BUILD_DEST" && ! -L "$DECISIONLIFT_BUILD_DEST" ]] || { echo "Nonempty or linked destination exists; inspect it before rebuilding: $DECISIONLIFT_BUILD_DEST" >&2; exit 2; }
# The wICE CPU build uses native Lustre scratch; Mindwell builds use native GPFS.
if [[ "${SLURM_CLUSTER_NAME:-}" == mindwell ]]; then
    DECISIONLIFT_BUILD_SCRATCH="${VSC_SCRATCH_GPFS1:-${VSC_SCRATCH_NODE:-${VSC_SCRATCH:-}}}"
else
    DECISIONLIFT_BUILD_SCRATCH="${VSC_SCRATCH_LUSTRE1:-${VSC_SCRATCH_NODE:-${VSC_SCRATCH:-}}}"
fi
[[ -n "$DECISIONLIFT_BUILD_SCRATCH" && -d "$DECISIONLIFT_BUILD_SCRATCH" ]] || { echo 'No existing scratch allocation is available.' >&2; exit 2; }
DECISIONLIFT_BUILD_WORK="$(mktemp -d "$DECISIONLIFT_BUILD_SCRATCH/decisionlift-container-$DECISIONLIFT_BUILD_PROVIDER-XXXXXX")"
# The output image and its seal live outside this private, per-attempt scratch directory.
readonly DECISIONLIFT_BUILD_WORK
cleanup_build_scratch() {
    local work="$DECISIONLIFT_BUILD_WORK"
    [[ -d "$work" && ! -L "$work" && "$work" == "$DECISIONLIFT_BUILD_SCRATCH/decisionlift-container-$DECISIONLIFT_BUILD_PROVIDER-"?????? ]] || return 0
    rm -rf --one-file-system -- "$work" || echo "Could not remove scratch at $work" >&2
}
trap 'build_rc=$?; cleanup_build_scratch; decisionlift_cleanup_runtime_cache "$build_rc"' EXIT
echo "Build scratch: $DECISIONLIFT_BUILD_WORK"
export APPTAINER_TMPDIR="$DECISIONLIFT_BUILD_WORK/apptainer-tmp"
export APPTAINER_CACHEDIR="$DECISIONLIFT_BUILD_WORK/apptainer-cache"
export CONDA_PKGS_DIRS="$DECISIONLIFT_BUILD_WORK/conda-packages"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
DECISIONLIFT_WRAPPER_ROOT="$(dirname "$(dirname "$(readlink -f "$(command -v wrap-install)")")")"
DECISIONLIFT_SITE_CONFIG="${CW_GLOBAL_YAML:-$DECISIONLIFT_WRAPPER_ROOT/default_config}"
if [[ -d "$DECISIONLIFT_SITE_CONFIG" ]]; then DECISIONLIFT_SITE_CONFIG="$DECISIONLIFT_SITE_CONFIG/config.yaml"; fi
[[ -f "$DECISIONLIFT_SITE_CONFIG" ]] || { echo 'No readable wrapper site configuration was found.' >&2; exit 2; }
"$DECISIONLIFT_BUILD_PYTHON" - "$DECISIONLIFT_SITE_CONFIG" "$DECISIONLIFT_BUILD_WORK" <<'PY'
import sys,yaml,shutil
from pathlib import Path
source,work=Path(sys.argv[1]),Path(sys.argv[2])
cfg=yaml.safe_load(source.read_text(encoding="utf-8"))
cfg.setdefault('force',{}).update(build_tmpdir_base=str(work),workdir=str(work),share_container=False,
    max_num_cpus=4,num_cpus=4,sqfs_options='-noappend -mem 2G -processors 4',
    singularity_executable_path=shutil.which('apptainer') or 'apptainer')
(work/'site.yaml').write_text(yaml.safe_dump(cfg),encoding='utf-8')
PY
export CW_GLOBAL_YAML="$DECISIONLIFT_BUILD_WORK/site.yaml"
# Tykky writes working files in scratch. The host controller imports from the DATA checkout.
decisionlift_assemble_image() (
    cd "$DECISIONLIFT_BUILD_WORK"
    bash "$@"
)
if [[ "$DECISIONLIFT_BUILD_MODE" == wrap ]]; then
    DECISIONLIFT_BUILD_SOURCE="$DECISIONLIFT_STAGING_ROOT/DecisionLift/environments/$DECISIONLIFT_BUILD_PROVIDER"
    [[ -x "$DECISIONLIFT_BUILD_SOURCE/bin/python" ]] || { echo 'No complete source environment; use new mode.' >&2; exit 2; }
    # The site's archival copy fails when propagating native Lustre ACLs into the image.
    # Patch only a private scratch copy; never edit the site installation or source ACLs.
    DECISIONLIFT_PRIVATE_WRAPPER="$DECISIONLIFT_BUILD_WORK/wrapper"
    mkdir "$DECISIONLIFT_PRIVATE_WRAPPER"
    cp -R -- "$DECISIONLIFT_WRAPPER_ROOT/." "$DECISIONLIFT_PRIVATE_WRAPPER"
    "$DECISIONLIFT_BUILD_PYTHON" - "$DECISIONLIFT_PRIVATE_WRAPPER" "$DECISIONLIFT_PACKAGE_REPO" <<'PY'
import sys
from pathlib import Path
root,repo=map(Path,sys.argv[1:])
template=root/'templates/wrap.sh'
expected='cp -a $CW_SOURCE_MOUNT_POINT/. $CW_INSTALLATION_PATH\ncd $CW_WORKDIR\nsource $CW_INSTALLATION_PATH/_post_install.sh'
if template.read_text(encoding="utf-8").strip()!=expected:
    raise ValueError('Site wrap template changed; review it before applying the ACL workaround')
template.write_bytes((repo/'scripts/wrap_environment_template.sh').read_bytes())
# Keep dispatch inside this private copy even if the site alias was absolute.
alias=root/'frontends/wrap-install'
alias.unlink(missing_ok=True)
alias.symlink_to('containerize')
print('Private scratch wrapper: copy contents/links/times without source ACLs or owners')
PY
    export CW_DEBUG_KEEP_FILES=1
    decisionlift_assemble_image "$DECISIONLIFT_PRIVATE_WRAPPER/frontends/wrap-install" --mask -w bin "$DECISIONLIFT_BUILD_SOURCE" --prefix "$DECISIONLIFT_BUILD_DEST"
else
    # Fail before building/copying an environment if the allocation has no index access.
    "$DECISIONLIFT_BUILD_PYTHON" -m decisionlift.platform.vsc.build_network
    "$DECISIONLIFT_BUILD_PYTHON" -m decisionlift.platform.vsc.runtime_profiles --check-wheels --provider "$DECISIONLIFT_BUILD_PROVIDER"
    "$DECISIONLIFT_BUILD_PYTHON" - "$DECISIONLIFT_BUILD_WORK" "$DECISIONLIFT_PACKAGE_REPO" "$DECISIONLIFT_BUILD_PROVIDER" "$DECISIONLIFT_STAGING_ROOT" "$DECISIONLIFT_TORCH_INDEX" "$DECISIONLIFT_RUNTIME_PROFILE" <<'DECISIONLIFT_POST_INSTALL'
import os,sys,shlex
from pathlib import Path
work,repo,provider,root,index,profile=sys.argv[1:]
q=shlex.quote
Path(work,'environment.yaml').write_text('channels: [conda-forge]\ndependencies: [python=3.12, pip]\n',encoding='utf-8')
from decisionlift.platform.vsc.runtime_profiles import checked_image_recipe
recipe=checked_image_recipe(provider,repo)
prefix_check='import os,sys; from pathlib import Path; expected=Path(os.environ["env_root"]).resolve(); actual=Path(sys.prefix).resolve(); print(f"Image interpreter: {actual}; expected: {expected}"); assert actual==expected, "Conda escaped the container installation root"; assert sys.version_info[:2]==(3,12), "Expected Python 3.12"'
lines=['set -euo pipefail','export PYTHONNOUSERSITE=1',f'python -I -c {q(prefix_check)}', f'cd {q(repo)}',
       f'export DECISIONLIFT_STAGING_ROOT={q(root)}', f'export VSC_DATA={q(os.environ["VSC_DATA"])}',
       f'export DECISIONLIFT_RUNTIME_PROFILE={q(profile)}']
lines += [f"python -m pip install torch=={recipe['torch']} torchvision=={recipe['torchvision']} --index-url {q(index)}"]
groups = recipe.get("groups", [])
spec = q(".[" + ",".join(e for e in recipe['extras'] if e not in groups) + "]")
spec += "".join(" --group " + q(e) for e in groups)
if provider=='perplexity':
    requirements=Path(root,'DecisionLift/checkpoints/decision_models/perplexity/requirements.txt')
    lines += [f'python -m pip install -r {q(str(requirements))} -e {spec}']
else:
    lines += [f'python -m pip install -e {spec}']

lines+=['python -m pip check',
        "python -c 'import torch; from decisionlift.platform.vsc.runtime_profiles import validate_build; validate_build(dict(torch_cuda=torch.version.cuda))'"]
if provider=='e5_tar':
    lines += ["python -c 'from decisionlift.models.encoders.tar import upstream; upstream(); from multabench.encoders.e5.e5_finetune import finetune_e5; print(\"TAR upstream imports passed\")'"]
elif recipe['decision']:
    lines += [f'python -m decisionlift.features.extraction.token_audit --check-only --provider {q(provider)}']
else:
    lines += [f"python -c 'from decisionlift.core.utils.config import load_yaml; from decisionlift.evaluations.common.predictors import verify_runtime; verify_runtime(load_yaml(\"B1/models\")[\"models\"][\"{provider}\"][\"runtime\"])'"]
Path(work,'post_install.sh').write_text('\n'.join(lines)+'\n',encoding='utf-8')
DECISIONLIFT_POST_INSTALL
    # Name-based creation/activation can resolve an existing host env1 despite envs_dirs.
    # Force the absolute image prefix in a private copy, leaving the site install untouched.
    DECISIONLIFT_PRIVATE_WRAPPER="$DECISIONLIFT_BUILD_WORK/wrapper"
    mkdir "$DECISIONLIFT_PRIVATE_WRAPPER"
    cp -R -- "$DECISIONLIFT_WRAPPER_ROOT/." "$DECISIONLIFT_PRIVATE_WRAPPER"
    "$DECISIONLIFT_BUILD_PYTHON" - "$DECISIONLIFT_PRIVATE_WRAPPER" <<'PY'
import sys
from pathlib import Path
from decisionlift.platform.vsc.container_templates import explicit_conda_prefix, pinned_miniforge
root=Path(sys.argv[1])
template=root/'templates/conda.sh'
template.write_text(pinned_miniforge(explicit_conda_prefix(template.read_text(encoding="utf-8"))),encoding='utf-8')
alias=root/'frontends/conda-containerize'
alias.unlink(missing_ok=True)
alias.symlink_to('containerize')
print('Private Conda template: explicit image prefix for creation and activation')
PY
    decisionlift_assemble_image "$DECISIONLIFT_PRIVATE_WRAPPER/frontends/conda-containerize" new --prefix "$DECISIONLIFT_BUILD_DEST" --pre-install "$DECISIONLIFT_PACKAGE_REPO/scripts/container_conda_pre_install.sh" --post-install "$DECISIONLIFT_BUILD_WORK/post_install.sh" "$DECISIONLIFT_BUILD_WORK/environment.yaml"
fi
cd "$DECISIONLIFT_PACKAGE_REPO"
if [[ "$DECISIONLIFT_BUILD_MODE" == wrap ]]; then
    "$DECISIONLIFT_BUILD_PYTHON" -m decisionlift.platform.vsc.containers seal "$DECISIONLIFT_BUILD_PROVIDER" --wrapped-existing
else
    "$DECISIONLIFT_BUILD_PYTHON" -m decisionlift.platform.vsc.containers seal "$DECISIONLIFT_BUILD_PROVIDER"
fi
echo 'Container sealed. No source environment was deleted. Run GPU contracts next.'
