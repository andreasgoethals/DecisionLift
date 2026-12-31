"""Explicit hardware routes; never assume cross-mounted storage is suitable for compute."""

import os
import re
from pathlib import Path, PurePosixPath

from decisionlift.core.utils.config import load_yaml


def project_export(root):
    """Encode the root in the stored plan. submission_command binds it before sbatch."""
    root = str(root)
    path = PurePosixPath(root)
    if (not path.is_absolute() or ".." in path.parts or path.name in {"DecisionLift", "JEVPFN"}
            or any(c in root for c in (",", "\n", "\r"))):
        raise ValueError("PROJECT override must name an absolute allocated shared root")
    return f"--export=ALL,DECISIONLIFT_DURABLE_ROOT={root}"


_INPUT_NAMES = ("DECISIONLIFT_PLUGINS", "DECISIONLIFT_FEATURE_STORE")
_INPUT_EXPORTS = tuple(name for key in _INPUT_NAMES for name in (key, f"APPTAINERENV_{key}"))


def array_input_paths():
    """Capture only the model and feature directories used while planning the array."""
    from decisionlift.core.registry import INCLUDE_ENV, include_paths

    inputs = {}
    folders = [str(path) for path in include_paths()]
    if folders:
        if any(os.pathsep in path for path in folders):
            raise ValueError("A plug-in directory contains the path separator")
        inputs[INCLUDE_ENV] = os.pathsep.join(folders)
    if root := os.environ.get("DECISIONLIFT_FEATURE_STORE"):
        folder = Path(root)
        if not folder.is_absolute() or folder.resolve() != folder or not folder.is_dir():
            raise ValueError("Expected an absolute staged feature directory")
        inputs["DECISIONLIFT_FEATURE_STORE"] = str(folder)
    return inputs


def _array_exports(inputs):
    """Use the same paths on the host and in the predictor container."""
    exports = {}
    for key, value in (inputs or {}).items():
        if (key not in _INPUT_NAMES
                or not value or any(c in value for c in ("\r", "\n", "\0"))):
            raise ValueError("Unexpected array input")
        exports[key] = exports[f"APPTAINERENV_{key}"] = value
    return exports


def submission_command(command, *, array_inputs=None):
    """Turn a reviewed plan into an argv with explicit process overrides.

    The site can try to reload the login environment for a comma-separated
    export list. Use plain ALL, replacing inherited routing variables before
    submission. Keep the original plan intact for receipt comparisons.
    """
    from decisionlift.core.utils import paths

    if not command or command[0] != "sbatch":
        return command
    flags = list(command)
    keys = ("DECISIONLIFT_DURABLE_ROOT", "DECISIONLIFT_EXECUTION_ROOT", "DECISIONLIFT_PUBLISH_DATASET")
    values = {}
    for i, flag in enumerate(flags[1:], 1):
        if not flag.startswith("-"):
            break
        if not flag.startswith("--export=ALL,"):
            continue
        for assignment in flag.split(",")[1:]:
            key, _, value = assignment.partition("=")
            if key not in keys or key in values or not value or any(c in value for c in ("\r", "\n")):
                raise ValueError(f"Unexpected or repeated submission variable {key!r}")
            values[key] = value
        flags[i] = "--export=ALL"
    if not values and array_inputs is None:
        return command
    if paths.on_cluster():
        checkout = str(paths.REPO_ROOT.resolve())
        if values.setdefault("DECISIONLIFT_EXECUTION_ROOT", checkout) != checkout:
            raise ValueError("Submission and reviewed execution checkout differ")
    values.update(_array_exports(array_inputs))
    clear = [key for key in keys if key not in values]
    if array_inputs is not None:
        clear.extend(key for key in _INPUT_EXPORTS if key not in values)
    clear.extend(key for key in ("SLURM_GET_USER_ENV", "SLURM_EXPORT_ENV") if key in os.environ)
    unset = [item for key in clear for item in ("-u", key)]
    return ["env", *unset, *(f"{key}={value}" for key, value in values.items()), *flags]


def recorded_sbatch(command, *, array_inputs=None):
    """Compare Slurm's SubmitLine with the sbatch portion of our recorded env wrapper."""
    allowed = {"DECISIONLIFT_DURABLE_ROOT", "DECISIONLIFT_EXECUTION_ROOT", "DECISIONLIFT_PUBLISH_DATASET"}
    clear = allowed | {"SLURM_GET_USER_ENV", "SLURM_EXPORT_ENV"}
    expected = _array_exports(array_inputs)
    if array_inputs is not None:
        clear.update(set(_INPUT_EXPORTS) - expected.keys())
        allowed.update(_INPUT_EXPORTS)
    i = 1
    seen = set()
    while command[i:i+1] == ["-u"] and i + 1 < len(command):
        key = command[i+1]
        if key not in clear or key in seen:
            raise ValueError("Unexpected submission environment")
        seen.add(key)
        i += 2
    while i < len(command) and "=" in command[i]:
        key, value = command[i].split("=", 1)
        if (key not in allowed or key in seen or not value
                or key in _INPUT_EXPORTS and value != expected.get(key)):
            raise ValueError("Unexpected submission environment")
        seen.add(key)
        i += 1
    if not allowed <= seen or command[i:i+1] != ["sbatch"]:
        raise ValueError("Incomplete submission environment")
    return command[i:]


def gpu_profile(name=None, *, runtime=None):
    """Resolve a native route; scratch workspaces are isolated per model runtime.

    This is configuration, not proof that the route is staged or GPU-compatible.
    The launcher must validate its stage receipt before loading any model.
    """
    configuration = load_yaml("0/scheduling")
    profiles = configuration["profiles"]
    name = name or configuration["default_gpu_profile"]
    if name not in profiles:
        raise ValueError("Unknown GPU scheduling profile")
    profile = dict(profiles[name])
    from decisionlift.platform.vsc.storage_config import configured_root

    project = configured_root()
    if project:
        project = project.as_posix()
        project_path = PurePosixPath(project)
        if (not project_path.is_absolute() or ".." in project_path.parts
                or project_path.name in {"DecisionLift", "JEVPFN"}):
            raise ValueError("PROJECT override must name an absolute allocated shared root")
        if profile.get("storage_mode") == "scratch_mirror":
            profile["durable_root"] = project
        else:
            profile["staging_root"] = project
    allowed = {"wice": {"gpu_h100"}, "mindwell": {"gpu_b200"}}
    if profile["partition"] not in allowed.get(profile["cluster"], set()):
        raise ValueError("Unsupported cluster/partition combination")
    root = profile.get("staging_root")
    if profile.get("storage_mode") == "scratch_mirror":
        scratch = os.environ.get("VSC_SCRATCH_GPFS1") or profile.get("scratch_root")
        # A workstation can render a portable plan before it has a VSC allocation.
        if not scratch and not (os.environ.get("VSC_DATA") or os.environ.get("SLURM_JOB_ID")):
            scratch = "/gpfs1/scratch/ALLOCATION"
        if not scratch:
            raise ValueError(
                "VSC_SCRATCH_GPFS1 or the configured native GPFS scratch root is required"
            )
        scratch_path = PurePosixPath(scratch)
        if (
            not scratch_path.is_absolute()
            or "gpfs" not in scratch.lower()
            or ".." in scratch_path.parts
        ):
            raise ValueError("The B200 working set must use an absolute native GPFS scratch path")
        if runtime is not None and not re.fullmatch(r"[a-z][a-z0-9_]*", runtime):
            raise ValueError("Invalid runtime workspace name")
        root = str(scratch_path / "decisionlift-work" / (runtime or "shared"))
        profile["staging_root"] = root
    native = "gpfs" if profile["cluster"] == "mindwell" else "lustre"
    if (
        not root
        or not PurePosixPath(root).is_absolute()
        or native not in root.lower()
        or ".." in PurePosixPath(root).parts
    ):
        raise ValueError("Supply the verified native GPFS/Lustre project allocation first")
    if PurePosixPath(root).name in {"DecisionLift", "JEVPFN"}:
        raise ValueError("staging_root is the allocation parent, not its DecisionLift directory")
    return profile


def cpu_cluster():
    """CPU jobs use the filesystem native to their explicitly selected authority."""
    from decisionlift.platform.vsc.storage_config import configured_root

    root = configured_root()
    return "mindwell" if root and root.as_posix().startswith("/gpfs") else "wice"


def reject_a100_allocation():
    """Enforce the owner's exclusion even if old scripts/CLI flags override routing."""
    partition = os.environ.get("SLURM_JOB_PARTITION", "").lower()
    cluster = os.environ.get("SLURM_CLUSTER_NAME", "wice").lower()
    if cluster == "wice" and (
        partition == "gpu"
        or partition.startswith("gpu_a100")
        or (partition == "interactive" and os.environ.get("SLURM_JOB_GPUS"))
    ):
        raise RuntimeError("A100 allocations are disabled by owner decision; use Mindwell gpu_b200")


def require_cpu_staging():
    """Allow connected CPU allocations; never download/copy weights on a GPU job."""
    partition = os.environ.get("SLURM_JOB_PARTITION", "").lower()
    # GPU ID zero is an allocated GPU, whereas a zero *count* means no GPUs.
    ids = any(os.environ.get(key) for key in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS"))
    counts = any(
        os.environ.get(key, "").strip() not in {"", "0"}
        for key in ("SLURM_GPUS", "SLURM_GPUS_ON_NODE", "SLURM_GPUS_PER_NODE", "SLURM_GPUS_PER_TASK")
    )
    if partition.startswith("gpu") or ids or counts:
        raise RuntimeError("Stage downloads on a connected CPU setup allocation before acquiring a GPU")
