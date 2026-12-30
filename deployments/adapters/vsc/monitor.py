"""Run an allocated command with bounded, compressed GPU telemetry on personal DATA."""

import argparse
import csv
import gzip
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, suppress

from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import write_json
from decisionlift.platform.vsc.control_runtime import (
    child_command,
    child_environment,
    host_step_command,
)


def _gpu_devices():
    return os.environ.get("SLURM_STEP_GPUS") or os.environ.get("SLURM_JOB_GPUS")


def gpu_sample():
    devices = _gpu_devices()
    if not devices:
        return []  # Never attribute another user's GPU to a CPU-only job.
    executable = os.environ.get("DECISIONLIFT_NVIDIA_SMI") or "nvidia-smi"
    query = [
        executable, "-i", devices,
        "--query-gpu=uuid,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw",
        "--format=csv,noheader,nounits",
    ]
    arguments = dict(capture_output=True, text=True, timeout=8, check=True)
    try:
        result = subprocess.run(query, **arguments)
    except subprocess.CalledProcessError as exc:
        # wICE's cgroup may expose allocation-global GPU 3 as its sole local GPU 0.
        # Never fall back to querying every GPU: resolve a UUID only if precisely
        # one GPU was allocated AND nvidia-smi can see precisely that one device.
        if (
            exc.returncode != 6
            or "No devices were found" not in str(exc.stdout or "")
            or not devices.isdecimal()
            or os.environ.get("CUDA_VISIBLE_DEVICES") != "0"
        ):
            raise
        inventory = subprocess.run(
            [executable, "--query-gpu=index,uuid", "--format=csv,noheader,nounits"],
            **arguments,
        )
        visible = list(csv.reader(io.StringIO(inventory.stdout), skipinitialspace=True))
        if len(visible) != 1 or len(visible[0]) != 2 or visible[0][0].strip() != "0":
            raise exc
        uuid = visible[0][1].strip()
        if not uuid.startswith("GPU-") or any(c.isspace() or c == "," for c in uuid):
            raise exc
        query[2] = uuid
        result = subprocess.run(query, **arguments)
    return list(csv.reader(io.StringIO(result.stdout), skipinitialspace=True))


def terminate_and_wait(child):
    """Retain the workspace lease until the child and its workers have stopped."""
    if child.poll() is None:
        child.terminate()
    return child.wait()


@contextmanager
def _sample_stream(target):
    """Expose a CSV only after gzip writes its footer. Keep interrupted samples for diagnosis."""
    partial = target.with_name(target.name + ".partial")
    with gzip.open(partial, "xt", encoding="utf-8", newline="") as stream:
        yield stream
    partial.replace(target)


def run(command, *, interval=10, host_step=False):
    if not command or interval < 1:
        raise ValueError("A command and positive sampling interval are required")
    job = os.environ.get("SLURM_JOB_ID")
    if not job or not paths.on_cluster():
        raise RuntimeError("Telemetry belongs inside a VSC allocation")
    phase = os.environ.get("DECISIONLIFT_PHASE", "0")
    from uuid import uuid4

    identity = f"{job}_{os.environ.get('SLURM_ARRAY_TASK_ID', '0')}_{uuid4().hex[:8]}"
    target = paths.logs_dir(phase) / "telemetry" / f"{identity}.csv.gz"
    receipt = paths.manifests_dir(phase) / "telemetry" / f"{identity}.json"
    stop = threading.Event()
    samples, errors, error_details = [], [], []
    started = time.monotonic()

    def collect():
        target.parent.mkdir(parents=True, exist_ok=True)
        with _sample_stream(target) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "elapsed_seconds",
                    "gpu_uuid",
                    "name",
                    "gpu_util_percent",
                    "memory_util_percent",
                    "vram_used_mib",
                    "vram_total_mib",
                    "power_w",
                ]
            )
            while not stop.is_set():
                try:
                    rows = gpu_sample()
                except (OSError, subprocess.SubprocessError) as exc:
                    if type(exc).__name__ not in errors:
                        errors.append(type(exc).__name__)
                    detail = {"type": type(exc).__name__}
                    if isinstance(exc, (subprocess.CalledProcessError, subprocess.TimeoutExpired)):
                        def excerpt(value):
                            return (value.decode("utf-8", errors="replace") if isinstance(value, bytes)
                                    else str(value or ""))[:2000]

                        detail.update(
                            returncode=getattr(exc, "returncode", None), command=exc.cmd,
                            stderr=excerpt(exc.stderr), stdout=excerpt(exc.stdout),
                        )
                    else:
                        detail["message"] = str(exc)[:2000]
                    if detail not in error_details and len(error_details) < 8:
                        error_details.append(detail)
                        print("GPU telemetry warning: " + json.dumps(detail), flush=True)
                else:
                    # Only query failures can be transient. A failed write leaves a partial file.
                    for row in rows:
                        writer.writerow([round(time.monotonic() - started, 3), *row])
                        if len(row) == 7:
                            with suppress(ValueError):
                                samples.append(float(row[2]))
                    stream.flush()
                stop.wait(interval)

    def sample():
        try:
            collect()
        except (OSError, ValueError, csv.Error) as exc:
            # Telemetry is diagnostic. Report write/close failures without hiding the child exit.
            errors.append(type(exc).__name__)
            error_details.append({"type": type(exc).__name__, "message": str(exc)[:2000]})

    # CPU allocations still need the host wrapper and exit receipt. There is
    # no GPU to sample, so avoid a thread and one empty gzip per array task.
    thread = threading.Thread(target=sample, daemon=True) if _gpu_devices() else None
    if thread is not None:
        thread.start()
    code, child = None, None
    previous = signal.getsignal(signal.SIGTERM)

    stopping = False

    def terminate(signum, frame):
        nonlocal stopping
        stopping = True
        if child is not None and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, terminate)
    try:
        if thread is not None:
            print(f"GPU telemetry -> {target}", flush=True)
        effective_command = child_command(command)
        # Scratch jobs can reuse an unrelocated PROJECT wrapper. Only the
        # model command needs the host. A relocated scratch image stays nested.
        if (os.environ.get("DECISIONLIFT_SHARED_IMMUTABLES") == "1"
                and command[0] == os.environ.get("DECISIONLIFT_PYTHON")):
            host_step = True
        if host_step:
            # Direct PROJECT images retain their publisher wrappers. Launch them
            # through the current allocation's host rather than nesting in control.
            effective_command = host_step_command(effective_command)
        child = subprocess.Popen(effective_command, env=child_environment())
        if stopping:
            child.terminate()
        code = child.wait()
        if stopping and not code:
            code = 128 + signal.SIGTERM
        return code if code >= 0 else 128 - code
    except BaseException:
        if child is not None:
            code = terminate_and_wait(child)
        raise
    finally:
        if thread is not None:
            stop.set()
            thread.join()
        signal.signal(signal.SIGTERM, previous)
        saved = thread is not None and target.is_file()
        if thread is not None and not saved:
            status = "failed"
        elif samples:
            status = "sampled"
        else:
            status = "failed" if errors else "no_samples"
        write_json(
            receipt,
            {
                "job_id": job,
                "cluster": os.environ.get("SLURM_CLUSTER_NAME"),
                "partition": os.environ.get("SLURM_JOB_PARTITION"),
                "cpus": os.environ.get("SLURM_CPUS_PER_TASK"),
                "command": command,
                "host_step": host_step,
                "samples_file": str(target) if saved else None,
                "exit_code": code,
                "wall_seconds": time.monotonic() - started,
                "gpu_samples": len(samples),
                "sampling_errors": errors,
                "sampling_error_details": error_details,
                "monitor_python": sys.executable,
                "nvidia_smi": os.environ.get("DECISIONLIFT_NVIDIA_SMI") or shutil.which("nvidia-smi"),
                "gpu_allocation": {
                    k: os.environ.get(k) for k in (
                        "SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "CUDA_VISIBLE_DEVICES"
                    )
                },
                "device_resolution": "allocation_ids_or_verified_single_visible_gpu_uuid",
                "sampling_status": status,
                "mean_gpu_util_percent": sum(samples) / len(samples) if samples else None,
                "peak_gpu_util_percent": max(samples) if samples else None,
                "note": "Sampled device activity, not a guarantee of kernel efficiency or continuous saturation",
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float)
    parser.add_argument("--host-step", action="store_true",
                        help="Start an original model wrapper outside the control image in this allocation")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    from decisionlift.core.utils.config import load_yaml

    interval = args.interval
    if interval is None:
        interval = load_yaml("0/scheduling")["monitor_interval_seconds"]
    raise SystemExit(run(command, interval=interval, host_step=args.host_step))


if __name__ == "__main__":
    main()
