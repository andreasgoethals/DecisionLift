"""Run from the checkout root with python -B -m src.utils.dev."""

import json
import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from . import _work as paths

# Project-owned paths only. Authentication settings (including HF_HOME) stay with the user.
WORK_PATHS = {
    "UV_PROJECT_ENVIRONMENT": ".venv",
    "PYTHONPYCACHEPREFIX": "cache/python",
    "RUFF_CACHE_DIR": "cache/ruff",
    "MYPY_CACHE_DIR": "cache/mypy",
    "MPLCONFIGDIR": "cache/matplotlib",
    "HF_HUB_CACHE": "models/huggingface/hub",
    "HF_XET_CACHE": "models/huggingface/xet",
    "HF_ASSETS_CACHE": "models/huggingface/assets",
    "HF_DATASETS_CACHE": "models/huggingface/datasets",
    "TORCH_HOME": "models/torch",
    "IPYTHONDIR": "cache/ipython",
    "DECISIONLIFT_RELEASE_STAGING": "temp/publish",
    "JUPYTER_RUNTIME_DIR": "temp/jupyter",
    "JUPYTER_CONFIG_DIR": "cache/jupyter",
    "JUPYTER_DATA_DIR": "cache/jupyter-data",
    "COVERAGE_FILE": "tests/.coverage",
    "TEMP": "temp",
    "TMP": "temp",
    "TMPDIR": "temp",
}
OVERRIDES = {
    "--no-locked",
    "--active",
    "--cache-dir",
    "--config-file",
    "--directory",
    "--env-file",
    "--frozen",
    "--isolated",
    "--link-mode",
    "--no-cache",
    "--no-config",
    "--no-project",
    "--no-sync",
    "--project",
    "--script",
    "--system",
    "--with",
    "--with-editable",
    "--with-requirements",
}


def locations():
    """Inspect routes without creating work, caches or a virtual environment."""
    work = paths.work_dir()
    routes = {key: paths.checked_child(work, name) for key, name in WORK_PATHS.items()}
    routes["UV_CACHE_DIR"] = paths.uv_cache_dir(work)
    routes["PROJECT_WORK_DIR"] = work
    return routes


def environment():
    routes = locations()
    work = paths.work_dir(claim=True)
    env = os.environ.copy()
    for key in (
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "PYTHONHOME",
        "UV_PROJECT",
        "UV_WORKING_DIR",
        "UV_ACTIVE",
        "UV_SYSTEM_PYTHON",
        "UV_FROZEN",
        "UV_NO_SYNC",
        "UV_NO_PROJECT",
        "UV_PYTHON_INSTALL_DIR",
        "UV_NO_CACHE",
        "UV_ISOLATED",
        "UV_LOCKED",
        "UV_PROJECT_ENVIRONMENT",
        "UV_UNLOCKED",
        "UV_TORCH_BACKEND",
        "PYTHONPATH",
        "UV_CONFIG_FILE",
        "UV_NO_CONFIG",
        "UV_UPGRADE",
        "UV_UPGRADE_PACKAGE",
        "UV_ENV_FILE",
    ):
        env.pop(key, None)
    routes["TEMP"].mkdir(parents=True, exist_ok=True)
    routes["COVERAGE_FILE"].parent.mkdir(exist_ok=True)
    env.update({key: str(path) for key, path in routes.items()})
    cache = paths.checked_child(work, "cache/pytest").as_posix()
    env["PYTEST_ADDOPTS"] = (
        env.get("PYTEST_ADDOPTS", "")
        + f' -o "cache_dir={cache}" -o tmp_path_retention_policy=failed'
    ).strip()
    env.update(
        UV_LINK_MODE="copy",
        UV_CONCURRENT_DOWNLOADS="1",
        UV_CONCURRENT_INSTALLS="2",
        UV_CONCURRENT_BUILDS="1",
        PIP_REQUIRE_VIRTUALENV="true",
        UV_PYTHON_DOWNLOADS="never",
        UV_NO_PYTHON_DOWNLOADS="1",
    )
    return env


def _finish_scratch(root: Path, status: int) -> None:
    # pytest owns the contents. Never sweep temp, recursively delete files or follow links.
    try:
        paths.reject_links(root)
        if status == 0:
            for child in root.iterdir():
                if child.name.startswith("pytest-of-"):
                    paths.reject_links(child)
                    child.rmdir()
        root.rmdir()
    except (OSError, ValueError):
        print(f"Retained test scratch: {root}", file=sys.stderr)


def _invoke(args, env):
    args = [args[0], "--project", str(paths.REPO_ROOT / "development"), *args[1:]]
    if args[0] != "run":
        return subprocess.call(["uv", *args], env=env, cwd=paths.REPO_ROOT)
    # A caller-supplied pytest base can delete another session's files on startup.
    if "--basetemp" in env.get("PYTEST_ADDOPTS", "") or (
        "pytest" in args and any(arg.split("=", 1)[0] == "--basetemp" for arg in args)
    ):
        raise SystemExit("Remove --basetemp. Each run owns its pytest temporary directory.")
    # A run can invoke pytest indirectly. Never let one session rotate another's fixtures.
    root = Path(tempfile.mkdtemp(prefix="pytest-", dir=env["TEMP"]))
    status = 1
    try:
        # Also enforce locking if a child argument named --locked consumed the CLI flag.
        child = {**env, "UV_LOCKED": "true", "PYTEST_DEBUG_TEMPROOT": str(root)}
        status = subprocess.call(["uv", *args], env=child, cwd=paths.REPO_ROOT)
        return status
    finally:
        _finish_scratch(root, status)


def check():
    """Run the project's local checks without updating the lock or rewriting source."""
    # Existing scientific source uses the release's formatting conventions.
    sources = ["src/utils", "tests/test_development.py"]
    lint = [
        "decisionlift",
        "tests",
        "study",
        "scripts",
        "setup.py",
        "deployments",
        "src",
        "extensions",
    ]
    env = environment()
    for command in (
        ["pytest", "-q"],
        ["ruff", "check", *lint],
        ["ruff", "format", "--check", *sources],
    ):
        print("Running", *command, flush=True)
        status = _invoke(["run", "--locked", "--extra", "dev", "python", "-m", *command], env)
        if status:
            return status
    print("Local tests, lint and formatting passed.")
    return 0


def _uv_args(args):
    # A literal -- separates uv options from application arguments with the same spelling.
    options = args[1 : args.index("--") if "--" in args else None]
    for option in options:
        flag = option.split("=", 1)[0]
        if flag in OVERRIDES or flag.startswith(("-C", "-s", "-w", "-n")):
            raise SystemExit(f"Cannot override project routing or locking with {flag}.")
        if args[0] != "lock" and (
            flag in {"--upgrade", "--upgrade-package"} or flag.startswith(("-U", "-P"))
        ):
            raise SystemExit("Use lock for explicit dependency updates.")
    if args[0] != "lock" and "--locked" not in options:
        return [args[0], "--locked", *args[1:]]
    return args


def _check_project():
    """The source package and offline development dependencies must remain aligned."""
    import hashlib

    project = tomllib.loads((paths.REPO_ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    dev = tomllib.loads(
        paths.checked_child(paths.REPO_ROOT, "development/pyproject.toml").read_text("utf-8")
    )
    pinned = dev["tool"]["decisionlift"]
    extras = project["optional-dependencies"]
    runtime = (paths.REPO_ROOT / "config/general/0/control_runtime.yaml").read_bytes()
    # This file is a flat mapping of exact controller package pins. Check
    # the projection even on a clean machine with no YAML library installed.
    packages = runtime.decode("utf-8").split("\npackages:", 1)[1]
    pins = sorted(
        name.strip() + "==" + version.strip().strip("'\"")
        for line in packages.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
        for name, version in [line.split(":", 1)]
    )
    expected = sorted({spec for name in pinned["extras"] for spec in extras[name]})
    if (
        sorted(dev["project"]["dependencies"]) != sorted(project["dependencies"])
        or dev["project"]["requires-python"] != project["requires-python"]
        or sorted(dev["project"]["optional-dependencies"]["dev"]) != expected
        or sorted(dev["dependency-groups"]["default-control"]) != pins
        or hashlib.sha256(runtime.replace(b"\r\n", b"\n")).hexdigest() != pinned["control-sha256"]
    ):
        raise SystemExit(
            "Development requirements have changed. Reconcile development/pyproject.toml and lock explicitly."
        )


def main(args):
    if not args or args == ["paths"]:
        print(json.dumps({key: str(path) for key, path in locations().items()}, indent=2))
        return 0
    if args[0] not in {"lock", "sync", "run", "tree", "check"}:
        raise SystemExit("Use paths, lock, sync, run, tree or check.")
    if args[0] == "check" and len(args) != 1:
        raise SystemExit("check takes no arguments. Use run for individual commands.")
    args = _uv_args(args)
    lock = paths.checked_child(paths.REPO_ROOT, "development/uv.lock")
    if args[0] != "lock" and not lock.is_file():
        raise SystemExit("Missing uv.lock. Restore the project lock or create the initial one.")
    _check_project()
    if args[0] == "check":
        return check()
    return _invoke(args, environment())


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
