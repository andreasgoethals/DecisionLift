"""Development routing is isolated from study storage and frozen tokenizer aliases."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest


@pytest.fixture
def dev(tmp_path, monkeypatch):
    for key in ("VSC_DATA", "SLURM_JOB_ID", "PYTEST_ADDOPTS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PROJECT_WORK_DIR", str(tmp_path / "workspace"))
    # The cluster home may be linked and pytest scratch may be inside an
    # already claimed workspace. Route the hypothetical shared cache outside
    # every such ancestor. These tests only inspect that path, never create it.
    base = tmp_path
    for parent in (tmp_path, *tmp_path.parents):
        if (parent / ".project-root").exists() or (parent / ".git").exists():
            base = parent.parent
    for key in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(key, str(base / "decisionlift-test-home"))
    monkeypatch.delenv("UV_CACHE_DIR", raising=False)
    return importlib.import_module("src.utils.dev")


def test_read_only_paths_and_owned_workspace(dev):
    work = dev.locations()["PROJECT_WORK_DIR"]
    assert not work.exists()
    env = dev.environment()
    assert env["UV_LINK_MODE"] == "copy"
    shared = Path.home() / "Project Work" / "_Shared" / "Package Cache"
    assert Path(env["UV_CACHE_DIR"]) == shared / "uv"
    assert env["HF_HUB_CACHE"].startswith(str(work))
    assert env.get("HF_HOME") == os.environ.get("HF_HOME")
    assert Path((work / ".project-root").read_text().strip()) == dev.paths.REPO_ROOT
    assert Path(env["TMP"]).parent == work
    (work / ".project-root").write_text("different owner")
    with pytest.raises(ValueError):
        dev.environment()


def test_refuse_unclaimed_or_nested_work(dev, monkeypatch):
    work = dev.locations()["PROJECT_WORK_DIR"]
    work.mkdir()
    (work / "unmanaged").touch()
    with pytest.raises(ValueError):
        dev.environment()
    monkeypatch.setenv("PROJECT_WORK_DIR", str(dev.paths.REPO_ROOT / "env"))
    with pytest.raises(ValueError):
        dev.locations()


@pytest.mark.parametrize("operation", ["run", "sync", "tree"])
def test_locked_resolution_only(dev, monkeypatch, tmp_path, operation):
    assert dev._uv_args([operation]) == [operation, "--locked"]
    with pytest.raises(SystemExit):
        dev._uv_args([operation, "--frozen"])
    with pytest.raises(SystemExit):
        dev._uv_args([operation, "--project", "elsewhere"])
    assert dev._uv_args([operation, "--", "python", "--frozen"])[1] == "--locked"
    monkeypatch.setattr(dev.paths, "REPO_ROOT", tmp_path)
    with pytest.raises(SystemExit, match="Missing uv.lock"):
        dev.main([operation])


def test_checkout_dev_and_frozen_aliases_coexist_in_both_import_orders(dev):
    for first, second in [("src.jev", "src.utils.dev"), ("src.utils.dev", "src.jev")]:
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import importlib as i; "
                f"i.import_module('{first}'); i.import_module('{second}'); "
                "assert i.import_module('src.utils.paths') is i.import_module('decisionlift.core.utils.paths')",
            ],
            cwd=dev.paths.REPO_ROOT,
            check=True,
        )


def test_deliberate_lock_reproduces_control(dev):
    dev._check_project()
    lock = dev.paths.REPO_ROOT / "development" / "uv.lock"
    if not lock.exists() and os.environ.get("VSC_DATA"):
        pytest.skip("Development environment is not shipped with cluster images")
    packages = tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
    assert any(p["name"] == "decisionlift-development" for p in packages)
    assert not any(p["name"] in {"torch", "causilo"} for p in packages)


def test_check_runs_the_same_lint_and_format_steps_as_ci(dev, monkeypatch):
    commands = []

    def record(args, env):
        commands.append(" ".join(args[args.index("python") :]))
        return 0

    monkeypatch.setattr(dev, "_invoke", record)
    assert dev.check() == 0
    workflow = dev.paths.REPO_ROOT / ".github" / "workflows" / "results.yml"
    checks = [
        line.split("run: ", 1)[1]
        for line in workflow.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("- run: python -m ruff ")
    ]
    assert len(checks) == 2
    assert checks == [cmd for cmd in commands if cmd.startswith("python -m ruff ")]
