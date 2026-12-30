"""Owned, disposable per-allocation caches; host-Python bootstrap needs only stdlib."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

MARKER = "_JEVPFN_RUNTIME_CACHE.json"


def identity():
    job = os.environ.get("SLURM_JOB_ID", "")
    cluster = os.environ.get("SLURM_CLUSTER_NAME")
    if not job.isdecimal() or cluster not in {"wice", "mindwell"}:
        raise RuntimeError("Runtime caches require a recognized Slurm allocation")
    return dict(job_id=job, cluster=cluster, uid=getattr(os, "getuid", lambda: None)())


def _scratch_roots():
    """Prefer node scratch. A bad symlink or inherited HOME must never become a cache."""
    current = identity()
    node = os.environ.get("VSC_SCRATCH_NODE")
    native = os.environ.get("VSC_SCRATCH_GPFS1" if current["cluster"] == "mindwell" else "VSC_SCRATCH_LUSTRE1")
    protected = [Path(os.environ[key]).resolve() for key in
                 ("HOME", "VSC_HOME", "VSC_DATA", "VSC_PROJECT_ROOT", "DECISIONLIFT_DURABLE_ROOT",
                  "DECISIONLIFT_PROJECT_ROOT")
                 if os.environ.get(key)]
    for value in (node, native):
        if not value or not Path(value).is_absolute():
            continue
        try:
            root = Path(value).resolve()
            if root.parent == root or any(root == path or path in root.parents for path in protected):
                continue
            if value == node:
                root.mkdir(parents=True, exist_ok=True)  # Some nodes supply an uncreated per-job prefix.
            if root.is_dir() and os.access(root, os.W_OK | os.X_OK):
                yield root
        except (OSError, RuntimeError):
            continue


def native_root():
    for root in _scratch_roots():
        return root
    raise ValueError("The allocation has no explicit native scratch directory")


def create():
    current = identity()
    root = native_root()
    target = Path(tempfile.mkdtemp(prefix="decisionlift-runtime-" + current["job_id"] + "-", dir=root))
    (target / MARKER).write_text(json.dumps(dict(**current, path=str(target))), encoding="utf-8")
    return target


def cleanup(target):
    current = identity()
    target = Path(target).absolute()
    if target.is_symlink() or target.parent not in _scratch_roots() or not target.name.startswith("decisionlift-runtime-" + current["job_id"] + "-"):
        raise ValueError("Runtime cleanup escaped this allocation's native scratch leaf")
    if not target.exists():
        return
    saved = json.loads((target / MARKER).read_text(encoding="utf-8"))
    if saved != dict(**current, path=str(target)):
        raise ValueError("Runtime cache belongs to another allocation or owner")
    if any(p.is_mount() for p in target.rglob("*") if p.is_dir() and not p.is_symlink()):
        raise ValueError("Runtime cache contains a mount; preserve it for review")
    shutil.rmtree(target)  # Only the verified temporary leaf; never follow links into other trees.


def forward(env):
    """Restore the verified per-job settings across a controller → host → model hop."""
    leaf = Path(env["DECISIONLIFT_RUNTIME_CACHE"])
    if not leaf.is_absolute() or not (leaf / MARKER).is_file():
        raise ValueError("Missing private cache in the parent image")
    private = (
        "XDG_CACHE_HOME", "PIP_CACHE_DIR", "MPLCONFIGDIR", "CUDA_CACHE_PATH", "TRITON_HOME",
        "TRITON_CACHE_DIR", "PYTORCH_KERNEL_CACHE_PATH", "TORCHINDUCTOR_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR", "HF_MODULES_CACHE", "HF_XET_CACHE", "HF_DATASETS_CACHE",
    )
    for key in private:
        path = Path(env[key])
        if not path.is_absolute() or not path.resolve().is_relative_to(leaf.resolve()):
            raise ValueError(f"{key} escaped the private runtime cache")
    for key in (*private, "DECISIONLIFT_RUNTIME_CACHE", "TORCH_HOME", "HF_HOME",
                "HF_HUB_CACHE", "TABPFN_MODEL_CACHE_DIR"):
        env["APPTAINERENV_" + key] = env[key]
    if env.get("DECISIONLIFT_IMAGE_ENVS"):
        env["APPTAINERENV_CONDA_ENVS_PATH"] = env["DECISIONLIFT_IMAGE_ENVS"]
        env["APPTAINERENV_DECISIONLIFT_IMAGE_ENVS"] = env["DECISIONLIFT_IMAGE_ENVS"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("create", "cleanup"))
    parser.add_argument("path", nargs="?", type=Path)
    args = parser.parse_args()
    if args.action == "create":
        print(create())
    else:
        if args.path is None:
            parser.error("cleanup requires the exact owned cache path")
        cleanup(args.path)
        print("Runtime cache removed: " + str(args.path))


if __name__ == "__main__":
    main()
