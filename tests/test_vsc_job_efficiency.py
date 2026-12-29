"""VSC startup, bounded transfer space and cleanup contracts, using isolated fixtures."""

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import digest
from decisionlift.platform.vsc import (
    benchmark_jobs,
    freeze,
    gpu_contracts,
    job_environment,
    transfer,
)
from tests.shell_support import bash_executable

SLURM = Path(__file__).resolve().parents[1] / "scripts/slurm"


def test_batch_time_uses_selected_route_in_both_directions():
    from decisionlift.evaluations.common import benchmark_sizing as sizing

    rates = {"seconds_per_training_row": 1}
    def batches(hours, rows):
        limits = SimpleNamespace(time_buckets_hours=(hours,))
        return list(sizing.task_batches(rates, [0, 1], [rows, rows], 1, limits=limits))

    assert batches(2, 600) == [[0], [1]]
    assert batches(48, 8000) == [[0, 1]]
    with pytest.raises(ValueError, match="2-hour"):
        batches(2, 1200)


@pytest.mark.parametrize("channel", ["cu130", "cu126"])
def test_build_preflight_uses_the_wheel_channel(monkeypatch, channel):
    from contextlib import nullcontext

    from decisionlift.platform.vsc import build_network

    monkeypatch.delenv("SLURM_CLUSTER_NAME", raising=False)
    monkeypatch.setenv("DECISIONLIFT_RUNTIME_PROFILE", {"cu130": "blackwell-cu130", "cu126": "legacy-cu126"}[channel])
    endpoints = []
    def probe(req, *, timeout):
        endpoints.append(req.full_url)
        return nullcontext(SimpleNamespace(status=200))
    monkeypatch.setattr(build_network, "urlopen", probe)
    build_network.check()
    assert [url for url in endpoints if "pytorch.org" in url] == [f"https://download.pytorch.org/whl/{channel}/"]


@pytest.mark.parametrize("builder", ["decision", "control"])
@pytest.mark.parametrize("rc", [0, 17])
def test_container_build_cleans_both_caches_and_keeps_status(tmp_path, builder, rc):
    script = (SLURM.parent / f"build_{builder}_container.sh").read_text()
    helper = (SLURM / "_runtime_cache.sh").read_text().split("decisionlift_route_caches()", 1)[0]
    helper = helper.split("decisionlift_cleanup_runtime_cache()", 1)[1]
    helper = "decisionlift_cleanup_runtime_cache()" + helper.replace("/usr/bin/python3 -I", "host_python")
    trap, = [line for line in script.splitlines() if line.startswith("trap ")]
    assert "export PIP_CACHE_DIR=" not in script
    driver = r"""
set -eu
decisionlift_runtime_cache=helper
decisionlift_cache_path=private
host_python() { test "$2" = cleanup && echo runtime; }
cleanup_build_scratch() { echo build; }
"""
    job = subprocess.run([bash_executable(), "-c", f"{driver}\n{helper}\n{trap}\nexit {rc}"],
                         cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert job.returncode == rc, job.stderr
    assert job.stdout.splitlines() == ["build", "runtime"]


def test_sealed_images_use_only_their_own_conda_prefixes():
    pinning = (SLURM / "_runtime_cache.sh").read_text().split("decisionlift_image_envs() {", 1)[1]
    driver = "decisionlift_image_envs() {" + pinning + r"""
readlink() {
    case "$2" in
      control/_bin/python) echo /LOCAL_TYKKY_c/miniforge/envs/env1/bin//python ;;
      model/_bin/python) echo /LOCAL_TYKKY_m/miniforge/envs/env1/bin/python3.12 ;;
      *) echo /data/shared/conda_envs/env1/bin/python ;;
    esac
}
decisionlift_image_envs control model || exit 1
[[ "$APPTAINERENV_CONDA_ENVS_PATH" == /LOCAL_TYKKY_c/miniforge/envs:/LOCAL_TYKKY_m/miniforge/envs ]] || exit 1
decisionlift_image_envs "" model || exit 1
[[ "$APPTAINERENV_CONDA_ENVS_PATH" == /LOCAL_TYKKY_m/miniforge/envs ]] || exit 1
if decisionlift_image_envs control untrusted; then exit 1; fi
if decisionlift_image_envs ""; then exit 1; fi
"""
    subprocess.run([bash_executable(), "-c", driver], check=True)


def test_leuven_scripts_avoid_mixed_memory_and_core_requests():
    for script in SLURM.glob("*.slurm"):
        headers = [line for line in script.read_text().splitlines() if line.startswith("#SBATCH")]
        if any("--cpus-per-task" in line for line in headers):
            assert not any("--mem" in line for line in headers), script.name


def test_gpu_submissions_do_not_bypass_the_private_cache_bootstrap():
    activation = (SLURM / "_activate_env.sh").read_text()
    assert activation.index("source scripts/slurm/_runtime_cache.sh") < activation.index(
        "source scripts/activate_b200_storage.sh")
    assert activation.index("source scripts/slurm/_runtime_cache.sh") < activation.index(
        "source scripts/activate_runtime.sh")

    # Benchmark arrays can receive a GPU partition at submission time.
    for script in SLURM.glob("*.slurm"):
        lines = [line.strip() for line in script.read_text().splitlines()]
        gpu = any(line.startswith("#SBATCH") and ("--gpu" in line or "gpu_b200" in line
                  or "--gres=gpu" in line) for line in lines)
        if not gpu and script.name != "benchmark_array.slurm":
            continue
        commands = [s for s in lines if s and not s.startswith("#")]
        assert any(s.startswith("source scripts/slurm/_activate_env.sh") for s in commands), script.name
        # The shell must remain alive to run its EXIT cleanup after the worker.
        assert not any(s.startswith("exec ") for s in commands), script.name


def test_every_job_honours_the_execution_checkout():
    for script in SLURM.glob("*.slurm"):
        source = script.read_text()
        assert "_execution_checkout.sh" in source, script.name
        assert 'cd "${VSC_DATA:?}/DecisionLift"' not in source, script.name


@pytest.mark.parametrize("release", [False, True])
def test_legacy_job_bootstrap_uses_expected_source(tmp_path, release):
    # The storage stub ends each run before activation or scheduling. The Git
    # check itself has a real worktree test in test_shell_environment.py.
    main = tmp_path / "DATA with spaces" / "DecisionLift"
    commit = "b" * 40
    frozen = main / "output/manifests/execution_sources" / commit
    for checkout in (main, frozen):
        helper = checkout / "scripts/slurm/_execution_checkout.sh"
        helper.parent.mkdir(parents=True)
        helper.write_bytes((SLURM / helper.name).read_bytes())
        (checkout / "scripts/storage_environment.sh").write_text('pwd -P\nexit 0\n')
    env = dict(os.environ, VSC_DATA=main.parent.as_posix(), SLURM_SUBMIT_DIR=main.as_posix(),
               SLURM_JOB_ID="301")
    env.pop("DECISIONLIFT_EXECUTION_ROOT", None)
    if release:
        env["DECISIONLIFT_EXECUTION_ROOT"] = frozen.as_posix()
    scripts = {SLURM / f"{name}.slurm": [] for name in
               ("0_cpu", "A0_geometry", "A1_shards", "feature_creation", "feature_recovery_test")}
    scripts.update({
        SLURM.parent / "build_control_container.sh": [],
        SLURM.parent / "build_decision_container.sh": ["liquid"],
        SLURM.parent / "setup_decision_env.sh": ["liquid"],
        SLURM.parent / "test_all.sh": [],
    })
    for script, args in scripts.items():
        job = subprocess.run(
            [bash_executable(), "-c", 'git() { echo "${2##*/}"; }; source "$0"',
             script.as_posix(), *args], env=env, cwd=tmp_path, capture_output=True,
            text=True, timeout=15,
        )
        assert job.returncode == 0, (script, job.stderr)
        assert job.stdout.strip().endswith("/" + (commit if release else main.name)), script


def test_migration_probes_have_one_cache_lifetime_per_runtime(tmp_path):
    root = tmp_path / "DecisionLift"
    scripts = root / "scripts/slurm"
    scripts.mkdir(parents=True)
    (scripts / "_execution_checkout.sh").write_text('decisionlift_main="$VSC_DATA/DecisionLift"\ncd "$decisionlift_main"\n')
    (scripts / "_activate_env.sh").write_text(r'''
    readonly runtime="$DECISIONLIFT_CONDA_ENV"
    XDG_CACHE_HOME="$(mktemp -d "$PWD/$runtime.XXXXXX")"
    DECISIONLIFT_PYTHON=fake DECISIONLIFT_MONITOR_PYTHON=fake
    decisionlift_run() { echo "$runtime" >> runs; }
    trap 'echo "$runtime" >> finished' EXIT
    ''')
    native = tmp_path / "scratch"
    (native / "decisionlift-migration-validation/decisionlift-work").mkdir(parents=True)
    source = (SLURM / "project_migration_gpu.slurm").read_text()
    # No real Python, scheduler, allocation or storage lookup in this shell fixture.
    commands = source.replace("/usr/bin/python3 -c", "echo /retired")
    if os.name == "nt":
        commands = commands.replace("mkdir -m 700", "mkdir")  # MSYS lacks POSIX directory modes.
    env = dict(os.environ, VSC_DATA=tmp_path.as_posix(), VSC_SCRATCH_GPFS1=native.as_posix(),
               DECISIONLIFT_DURABLE_ROOT="/gpfs1/project/fixture")
    env.pop("DECISIONLIFT_EXECUTION_ROOT", None)
    job = subprocess.run([bash_executable(), "-c", commands, "job", "cloudflare"], cwd=root,
                         env=env, capture_output=True, text=True, timeout=15)
    assert job.returncode == 0, job.stderr
    assert (root / "runs").read_text().splitlines() == ["cloudflare"] * 4
    assert (root / "finished").read_text().splitlines() == ["cloudflare"] * 2


def test_array_startup_verifies_source_once_and_rejects_drift(isolated_output, monkeypatch, capsys):
    paths.staging_root().mkdir(parents=True)
    monkeypatch.setenv("SLURM_JOB_ID", "301")
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "mindwell")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "16")
    frozen = {"frozen": True, "source_sha256": "abc"}
    check = Mock(return_value=frozen)
    monkeypatch.setattr(freeze, "check_if_present", check)
    body = {"frozen": frozen, "route": {"cluster": "mindwell"}, "version": 2, "threads_per_worker": 8,
            "tasks": [{"dataset_id": "first", "workers": 1}, {"dataset_id": "second", "workers": 2}]}
    manifest = isolated_output / "manifest.json"
    manifest.write_text(json.dumps(body))
    monkeypatch.setattr(sys, "argv", ["job_environment", "--benchmark-array", str(manifest), digest(body), "1"])
    job_environment.main()
    assert capsys.readouterr().out.splitlines() == [str(paths.checkpoints_dir()), "second", "8"]
    check.assert_called_once_with()
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "15")
    with pytest.raises(RuntimeError, match="CPU allocation"):
        job_environment.main()
    check.return_value = {"frozen": False}
    with pytest.raises(ValueError, match="frozen source changed"):
        job_environment.main()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("array,fail_setup", [(False, False), (True, False), (True, True)])
def test_activation_one_image_start_cleanup_pinned_even_on_failure(tmp_path, array, fail_setup):
    # Simulate host and model interpreters in Bash, including a worktree with spaces.
    root = tmp_path / "release with spaces"
    scripts = root / "scripts"
    (scripts / "slurm").mkdir(parents=True)
    (scripts / "activate_b200_storage.sh").write_text("")
    (scripts / "activate_runtime.sh").write_text("DECISIONLIFT_PYTHON=model_python\n")
    helper = (SLURM / "_runtime_cache.sh").read_text().replace("/usr/bin/python3 -I", "host_python")
    (scripts / "slurm/_runtime_cache.sh").write_text(helper)
    (scripts / "slurm/_limix_cache.sh").write_text("exit 19\n" if fail_setup else "decisionlift_host_model_env=()\n")
    activation = (SLURM / "_activate_env.sh").read_text().replace("/usr/bin/python3 -I", "host_python")
    (scripts / "slurm/_activate_env.sh").write_text(activation)
    driver = r'''
    model_python() {
        [[ "$1" == -m && "$2" == *.job_environment ]] || return 21
        [[ "$APPTAINERENV_CUDA_CACHE_PATH" == "/tmp/owned cache/nv" ]] || return 24
        echo startup >> "$log"
        echo "/gpfs/space here/checkpoints"
        if [[ "$#" -gt 2 ]]; then
            [[ "$3" == --benchmark-array && "$4" == "array file" && "$6" == 1 ]] || return 22
            [[ "$OPENBLAS_NUM_THREADS" == 1 ]] || return 23
            echo second
            echo 8
        fi
    }
    mkdir() { [[ "$*" == "-p -- /tmp/owned cache/"* ]]; }
    host_python() {
        echo "$1 $2 ${3:-}" >> "$log"
        if [[ "$2" == create ]]; then echo "/tmp/owned cache"; fi
    }
    log="$PWD/actions"
    source scripts/slurm/_activate_env.sh "$@"
    for name in TORCHINDUCTOR_CACHE_DIR TORCH_EXTENSIONS_DIR CUDA_CACHE_PATH TRITON_CACHE_DIR PIP_CACHE_DIR HF_MODULES_CACHE HF_XET_CACHE; do
        inside="APPTAINERENV_$name"
        [[ "${!name}" == "$XDG_CACHE_HOME/"* && "${!name}" == "${!inside}" ]]
    done
    [[ "$APPTAINERENV_HF_HUB_CACHE" == "$HF_HOME/hub" ]]
    [[ "$HF_HOME" == "/gpfs/space here/checkpoints/huggingface" ]]
    [[ "$TORCH_HOME" == "/gpfs/space here/checkpoints/torch" ]]
    [[ "$TABPFN_MODEL_CACHE_DIR" == "/gpfs/space here/checkpoints/tabpfn" ]]
    expected=14
    if [[ "$#" -gt 0 ]]; then
        [[ "$DECISIONLIFT_PUBLISH_DATASET" == second ]]
        expected=8
    fi
    [[ "$SLURM_CPUS_PER_TASK" == 14 && "$OPENBLAS_NUM_THREADS" == "$expected" ]]
    [[ "$OMP_NUM_THREADS" == "$expected" && "$MKL_NUM_THREADS" == "$expected" ]]
    cd ..
    export XDG_CACHE_HOME=/unrelated
    '''
    args = ["--benchmark-array", "array file", "sha", "1"] if array else []
    job = subprocess.run([bash_executable(), "-c", driver, "run", *args], cwd=root,
                         env=dict(os.environ, SLURM_JOB_PARTITION="gpu_b200", SLURM_CPUS_PER_TASK="14"),
                         capture_output=True, text=True, timeout=15)
    assert job.returncode == (19 if fail_setup else 0), job.stderr
    created, startup, cleaned = (root / "actions").read_text().splitlines()
    assert startup == "startup"
    assert created.endswith("runtime_cache.py create ")
    assert cleaned == created.removesuffix("create ") + "cleanup /tmp/owned cache"


@pytest.mark.parametrize("stuck", [False, True])
def test_partial_worker_launch_stops_and_reaps_the_started_worker(monkeypatch, stuck):
    body = {"gpu": True, "threads_per_worker": 8}
    task = {"workers": 2}
    monkeypatch.setattr(benchmark_jobs, "array_item", lambda *args: (body, task))
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(16)), raising=False)
    child = Mock()
    child.poll.return_value = None
    if stuck:
        child.wait.side_effect = [subprocess.TimeoutExpired("worker", 10), 1]
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=[child, OSError("launch failed")]))
    with pytest.raises(OSError, match="launch failed"):
        benchmark_jobs.execute("manifest", "sha", 0)
    child.terminate.assert_called_once_with()
    assert child.kill.call_count == int(stuck)
    assert child.wait.call_count == 1 + int(stuck)
    with pytest.raises(ValueError, match="worker index"):
        benchmark_jobs.execute("manifest", "sha", 0, worker=-1)


def test_gpu_contract_detaches_and_closes_counts_on_failure(isolated_output, monkeypatch):
    paths.staging_root().mkdir(parents=True)
    monkeypatch.setenv("SLURM_JOB_ID", "302")
    counts = isolated_output / "counts.sqlite3"
    counts.touch()
    attached = []
    counter = SimpleNamespace(cache_db=None, attach_cache=attached.append)
    cuda = SimpleNamespace(max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0)
    client = SimpleNamespace(counter=counter, torch=SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(gpu_contracts, "inference_environment", lambda: None)
    monkeypatch.setattr(gpu_contracts, "checked_inputs", lambda provider: ({}, counts))
    monkeypatch.setattr(gpu_contracts, "real_sample", lambda *args: [])
    monkeypatch.setattr(gpu_contracts, "SelfHostedClient", Mock(return_value=client))
    monkeypatch.setattr(gpu_contracts, "MeasuredClient", Mock(side_effect=RuntimeError("measurement failed")))
    with pytest.raises(RuntimeError, match="measurement failed"):
        gpu_contracts.run("h2o", execute=True)
    assert attached[1:] == [None]
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        attached[0].execute("SELECT 1")


def test_failed_export_removes_only_its_private_partial(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    source = paths.results_dir(phase="B1") / "result.bin"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"fixture")
    foreign = transfer.transfer_dir() / "other.partial"
    foreign.parent.mkdir(parents=True)
    foreign.write_bytes(b"other transfer")
    write = transfer._write_member

    def interrupt(*args):
        write(*args)
        raise OSError("disk full")

    monkeypatch.setattr(transfer, "_write_member", interrupt)
    with pytest.raises(OSError, match="disk full"):
        transfer.export_bundle()
    assert list(foreign.parent.iterdir()) == [foreign]
    assert foreign.read_bytes() == b"other transfer"
    assert source.read_bytes() == b"fixture"


def test_transfer_streams_outputs_and_keeps_only_one_database_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    folder = paths.results_dir(phase="B1")
    folder.mkdir(parents=True)
    raw = folder / "result.bin"
    raw.write_bytes(b"contents" * 150_000)
    for name in ("one.sqlite3", "two.sqlite3"):
        (folder / name).touch()
    original = transfer.snapshot
    previous = []

    def snapshot(*args):
        assert not any(path.exists() for path in previous)
        copied = original(*args)
        previous.append(copied)
        return copied

    monkeypatch.setattr(transfer, "snapshot", snapshot)
    monkeypatch.setattr(transfer.shutil, "copyfile", Mock(side_effect=AssertionError("unnecessary copy")))
    with zipfile.ZipFile(transfer.export_bundle()) as archive:
        records = json.loads(archive.read("manifest.json"))["files"]
        record = next(r for r in records if r["path"].endswith(raw.name))
        assert archive.read(record["member"]) == raw.read_bytes()
        assert record["sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert len(previous) == 2 and not any(path.exists() for path in previous)


def test_failed_import_does_not_replace_a_local_partial(tmp_path, monkeypatch):
    source, destination = tmp_path / "source.bin", tmp_path / "result.bin"
    source.write_bytes(b"source")
    other = tmp_path / "result.bin.partial"
    other.write_bytes(b"other")

    def fail(_source, target):
        target.write_bytes(b"incomplete")
        raise OSError("copy failed")

    monkeypatch.setattr(transfer.shutil, "copyfile", fail)
    with pytest.raises(OSError, match="copy failed"):
        transfer._publish_file(source, destination)
    assert set(tmp_path.iterdir()) == {source, other}
    assert other.read_bytes() == b"other"


def test_import_preserves_concurrent_destination(tmp_path, monkeypatch):
    source, dest = tmp_path / "source", tmp_path / "dest"
    source.write_bytes(b"new")
    copy = transfer.shutil.copyfile

    def race(src, tmp):
        copy(src, tmp)
        dest.write_bytes(b"other")

    monkeypatch.setattr(transfer.shutil, "copyfile", race)
    with pytest.raises(ValueError, match="Concurrent"):
        transfer._publish_file(source, dest)
    assert dest.read_bytes() == b"other"


def test_all_gpu_entry_points_keep_the_cache_owning_shell():
    for path in SLURM.glob("*.slurm"):
        body = path.read_text()
        if ("gpu_b200" in body or "--gres=gpu" in body or "--gpus" in body
                or path.name == "benchmark_array.slurm"):
            assert "source scripts/slurm/_activate_env.sh" in body, path.name
        if "_activate_env.sh" in body or "activate_conda.sh" in body:
            assert not any(line.lstrip().startswith("exec ") for line in body.splitlines()), path.name


def test_private_gpu_runner_fails_closed_and_cleans_up_after_worker_exit(tmp_path):
    scripts = tmp_path / "scripts/slurm"
    scripts.mkdir(parents=True)
    (scripts / "gpu_worker.sh").write_bytes((SLURM / "gpu_worker.sh").read_bytes())
    # Fake host bootstrap only. Use real Bash, mkdir and sha256sum on Windows and Linux.
    helper = (SLURM / "_runtime_cache.sh").read_text().replace("/usr/bin/python3 -I", "host_python")
    (scripts / "_runtime_cache.sh").write_bytes(helper.encode())
    runtime = tmp_path / "deployments/adapters/vsc/runtime_cache.py"
    runtime.parent.mkdir(parents=True)
    runtime.touch()
    driver = r"""
    set -eu
    export SLURM_CLUSTER_NAME=mindwell SLURM_JOB_PARTITION=gpu_b200 SLURM_JOB_ID=456
    export root="$PWD" APPTAINERENV_TRITON_CACHE_DIR=/stale CUDA_CACHE_PATH=/stale
    host_python() {
        case "$2" in
            create) echo "$root/private leaf" ;;
            cleanup) test "$3" = "$root/private leaf" && echo done >> "$root/cleaned" ;;
        esac
    }
    readlink() { echo /LOCAL_TYKKY_verified/miniforge/envs/env1/bin//python; }
    export -f host_python readlink
    for name in control-v1 blackwell-cu130/strands; do
        mkdir -p "containers/$name/bin"
        echo '#!/bin/bash' > "containers/$name/bin/python"
        chmod +x "containers/$name/bin/python"
    done
    mkdir checkpoints
    cat > worker.sh <<'WORKER'
    set -eu
    [[ "$1" == "model test" ]]
    [[ "$PWD" == "$root" && "$TMPDIR" == "$root/private leaf/tmp" ]]
    [[ "$APPTAINERENV_TMPDIR" == "$TMPDIR" ]]
    [[ "$APPTAINERENV_CONDA_ENVS_PATH" == /LOCAL_TYKKY_* ]]
    [[ "$APPTAINERENV_TRITON_CACHE_DIR" == "$root/private leaf/triton" ]]
    [[ "$CUDA_CACHE_PATH" == "$root/private leaf/nv" ]]
    [[ "$HF_HOME" == "$root/checkpoints/huggingface" ]]
    [[ -d "$TORCHINDUCTOR_CACHE_DIR" && -d "$APPTAINERENV_CUDA_CACHE_PATH" ]]
    echo alright >> called
    trap 'echo success' EXIT
    exit 18
    WORKER
    receipt=$(sha256sum scripts/slurm/gpu_worker.sh scripts/slurm/_runtime_cache.sh \
                       deployments/adapters/vsc/runtime_cache.py | sha256sum | cut -d' ' -f1)
    worker=$(sha256sum worker.sh | cut -d' ' -f1)
    go() {
        bash scripts/slurm/gpu_worker.sh "$root" "$receipt" "$root" strands "$root/worker.sh" "$worker" "model test"
    }
    go && exit 40 || [[ $? == 18 ]]
    [[ "$(cat cleaned)" == done && "$(cat called)" == alright ]]
    echo changed >> worker.sh
    go && exit 41
    worker=$(sha256sum worker.sh | cut -d' ' -f1)
    echo changed >> deployments/adapters/vsc/runtime_cache.py
    go && exit 42
    [[ "$(cat cleaned)" == done && "$(cat called)" == alright ]]
    """
    job = subprocess.run([bash_executable(), "-c", textwrap.dedent(driver)], cwd=tmp_path,
                         capture_output=True, text=True, timeout=30)
    assert job.returncode == 0, job.stderr
