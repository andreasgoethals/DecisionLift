"""Private cache smoke test for the production and qualification B200 entry points.

Run with the sealed model interpreter under gpu_worker.sh. No data or weights.
"""

import os
import sys
import tempfile
from pathlib import Path


def check_environment():
    env = os.environ
    leaf = Path(env["DECISIONLIFT_RUNTIME_CACHE"]).resolve(strict=True)
    prefix = Path(sys.prefix).resolve(strict=True)
    if prefix != Path(env["CONDA_PREFIX"]).resolve(strict=True):
        raise RuntimeError("The activated image and interpreter disagree")
    if prefix.parent not in [Path(p) for p in env["DECISIONLIFT_IMAGE_ENVS"].split(":")]:
        raise RuntimeError("The runtime selected a host environment")
    if not (leaf / "_JEVPFN_RUNTIME_CACHE.json").is_file():
        raise RuntimeError("The owned host cache is invisible in this image")
    for key in ("XDG_CACHE_HOME", "CUDA_CACHE_PATH", "TRITON_HOME", "TRITON_CACHE_DIR",
                "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "PYTORCH_KERNEL_CACHE_PATH",
                "PIP_CACHE_DIR", "MPLCONFIGDIR", "HF_MODULES_CACHE", "HF_XET_CACHE", "HF_DATASETS_CACHE"):
        path = Path(env[key]).resolve(strict=True)
        if not path.is_relative_to(leaf):
            raise RuntimeError(f"{key} escaped allocation scratch")
        with tempfile.TemporaryFile(dir=path) as output:
            output.write(b"ok")
        print(key, path, flush=True)
    print("Verified sealed interpreter", prefix, flush=True)
    return leaf


def check_compilers(leaf):
    from torch._inductor.runtime.runtime_utils import cache_dir
    from triton.runtime.cache import get_cache_manager

    for folder in (cache_dir(), get_cache_manager("0" * 64).cache_dir):
        if not Path(folder).resolve().is_relative_to(leaf):
            raise RuntimeError("The compiler ignored the private path")
        print("Resolved", folder, flush=True)


def check_b200(leaf):
    import torch

    if not torch.cuda.is_available() or "B200" not in torch.cuda.get_device_name(0):
        raise RuntimeError("A real B200 is required for GPU validation")
    print(torch.cuda.get_device_name(0), flush=True)
    check_compilers(leaf)
    x = torch.arange(64, device="cuda", dtype=torch.float32)
    y = torch.compile(lambda a: a * 2 + 1, fullgraph=True, backend="inductor")(x)
    torch.testing.assert_close(y, 2 * x + 1, rtol=0, atol=0)
    check_compilers(leaf)
    if not any((leaf / "inductor").rglob("*.py")):
        raise RuntimeError("No generated code in the private TorchInductor cache")
    print("Verified B200 compiled result", flush=True)


if __name__ == "__main__":
    private = check_environment()
    if sys.argv[1:] == ["--cpu"]:
        check_compilers(private)
        print("CPU environment only", flush=True)
    elif not sys.argv[1:]:
        check_b200(private)
    else:
        raise SystemExit("Pass --cpu for environment checks or no arguments on a B200")
