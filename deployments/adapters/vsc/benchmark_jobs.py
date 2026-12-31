"""Write bounded, bundled Slurm array plans; never submit jobs or enable experiments.

One array task runs a time-bounded group of supported arms of one dataset for one predictor and phase
(each arm: five folds, resumed by the evaluation store). Group B phases (B1-B6, including the B6
text-column refits and B5 training-size curves) use the same bundling. Inputs are loaded once per
process; every arm and fit is evaluated exactly as a single-arm task would evaluate
it. A task may run several worker processes concurrently on one B200 or on disjoint
CPU cores; each worker keeps the reviewed thread count, so settings identities and
resume are unchanged. Concurrent GPU workers are recorded in each fold's resources.
CPU-only predictors (CatBoost, LightGBM, linear/logistic regression) request no GPU.
Smaller datasets are ordered first. One profile per manifest prevents speculative
duplicate submissions on several clusters.
"""

import argparse
import json
import os
import shlex
import signal
import sqlite3
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

from decisionlift.core.registry import predictor as registered_predictor
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.serialization import digest, file_sha256, write_json
from decisionlift.evaluations.common import benchmark_sizing as sizing
from decisionlift.evaluations.common.campaign import benchmark_plan, run_arm, task_cache
from decisionlift.evaluations.common.design import cohort_name
from decisionlift.evaluations.common.predictors import predictor_runtime_settings
from decisionlift.platform.vsc import allocation_limits

THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")


def __getattr__(name):
    if name == "CPU_ONLY_MODELS":
        from decisionlift.evaluations.common import predictors

        return predictors.CPU_ONLY_MODELS
    raise AttributeError(name)


def _dataset_rows():
    from decisionlift.core.registry import load_catalog

    rows = {}
    for entry in load_catalog()["datasets"]:
        stats = entry.get("paper_summary") or {}
        rows[entry["id"]] = (int(stats.get("rows") or 0),
                             int(stats.get("text_columns") or 0) + int(stats.get("non_text_columns") or 0))
    return rows


def _review(body):
    from decisionlift.evaluations.common.qualification import release_file

    if body.get("profile_fold"):
        raise ValueError("A production release cannot be used for B0 profiling")
    return release_file(body["b0_release"], phase=body["phase"], cohort=body["cohort"], model=body["model"],
                        providers={arm.get("provider") for arm in body.get("arms", ())})


def plan(phase, model, *, profile=None, concurrency=8, profile_fold=False, workers=None,
         profile_summary=None, cohort="all", profile_runtime=None, gpus_per_node=1, b0_release=None,
         feature_set=None, b5_revision=None):
    from decisionlift.evaluations.common.design import cohort_record
    from decisionlift.platform.vsc.scheduling import gpu_profile

    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("Positive array concurrency required")
    if b5_revision is not None and (phase != "B5" or profile_fold
                                    or type(b5_revision) is not int or b5_revision not in (2, 3)
                                    or (b5_revision == 3 and model != "linear")):
        raise ValueError("B5 production supports revision 2 and linear-only revision 3")
    if feature_set is not None and profile_fold:
        raise ValueError("Feature-set filtering is for production only. B0 profiles cover the full plan.")
    release = {}
    if b0_release is not None:
        path = Path(b0_release).resolve(strict=True)
        release["b0_release"] = {"path": str(path), "sha256": file_sha256(path)}
        _review({**release, "phase": phase, "cohort": cohort, "model": model, "profile_fold": profile_fold})
    if profile_runtime is not None and (
        model != "linear" or not profile_fold or profile_runtime not in {"DecisionLift", "linear"}
    ):
        raise ValueError("Only linear fold profiling can select the controller or linear predictor image")
    runtime = predictor_runtime_settings(model)
    gpu = runtime["device"].startswith("cuda")
    if registered_predictor(model).cpu_only and gpu:
        raise ValueError(f"{model} is a CPU-node predictor; its runtime must not request CUDA")
    threads = int(runtime.get("threads", 8))
    route = gpu_profile(profile, runtime=model)
    limits = allocation_limits(route["cluster"])
    if not gpu and route.get("storage_mode") == "scratch_mirror":
        # CPU predictors run natively against PROJECT; they have no GPU scratch
        # staging dependency and must not receive an uncreated GPU working set.
        route = {**route, "staging_root": route["durable_root"], "partition": "batch_graniterapids"}
        route.pop("storage_mode")
    if type(gpus_per_node) is not int or not 1 <= gpus_per_node <= 8:
        raise ValueError("Choose one to eight GPUs per Mindwell node")
    if gpus_per_node > 1 and (not gpu or route["cluster"] != "mindwell" or profile_fold):
        raise ValueError("Multi-GPU packing requires a scientific Mindwell GPU run")
    candidates = [a for a in benchmark_plan(cohort=cohort, only_phase=phase, only_model=model)
                  if a["phase"] == phase and a["model"] == model]
    if b5_revision is not None:
        candidates = [a for a in candidates if a.get("b5_fit_version") == b5_revision]
        if not candidates:
            raise ValueError(f"No B5 revision {b5_revision} arms for {model}")
    if feature_set is not None:
        # Select complete arms before assigning task indices or binding any B5
        # controls. The cohort, provider identities and scientific recipes stay intact.
        candidates = [a for a in candidates if a["feature_set"] == feature_set]
        if not candidates:
            raise ValueError(f"No {phase} arms for {model} with feature set {feature_set!r}")
    from decisionlift.core.class_support import eligible_arm

    arms = [a for a in candidates if eligible_arm(a)]
    if profile_fold:
        from decisionlift.evaluations.common.qualification import profile_plan

        arms = profile_plan(arms, cohort=cohort)
    excluded = [a for a in candidates if not eligible_arm(a)]
    if not arms:
        raise ValueError("No supported arms for this phase/model")
    if profile_summary is None and not profile_fold and paths.on_cluster():
        from decisionlift.evaluations.common.qualification import PHASE_CONFIGS, acceptance_for

        acceptance = str(path) if release else load_yaml(PHASE_CONFIGS[phase]).get("gate_acceptance")
        receipts = {acceptance_for(acceptance, provider) for provider in {a.get("provider") for a in arms}}
        # A B6 column refit uses the B1 training population. Bound large multiclass
        # and regression costs with the same admitted predictor's B1 profiles too.
        phases = ("B6", "B1") if phase == "B6" else (phase,)
        profiles = [row for path in sorted(receipts, key=str) for measured in phases
                    for row in sizing.profile_records(model, phase=measured,
                                                      cluster=route["cluster"], acceptance=path)]
        profile_summary = sizing.phase_summary(phase, profiles)
    sizes = _dataset_rows()
    groups = {}
    for index, arm in enumerate(arms):
        groups.setdefault(arm.get("dataset_id"), []).append(index)
    tasks = []
    for dataset_id, indices in groups.items():
        rows, width = sizes.get(dataset_id, (0, 0))
        count = sizing.workers(
            profile_summary, gpu=gpu, threads=threads, arms=len(indices), limits=limits,
            requested=1 if profile_fold or (gpu and route["cluster"] != "mindwell") else workers,
        )
        if gpus_per_node > 1:
            # One independent process per granted GPU. No model or optimizer is shared.
            count = min(gpus_per_node, len(indices), workers or gpus_per_node)
        workloads = {i: (arms[i]["training_size"], (rows + 4) // 5) if arms[i].get("training_size")
                     else rows for i in indices}
        bundled = []
        for i in indices:
            cost = sizing.estimated_arm_seconds(profile_summary, workloads[i])
            if not profile_fold and cost is not None and cost > 12 * 3600:
                request = sizing.resources(profile_summary, gpu=gpu, threads=threads, workers_per_task=1,
                                           arm_rows=[workloads[i]], fold_count=1, limits=limits)
                for fold in range(5):
                    tasks.append({"dataset_id": dataset_id, "gpus": int(gpu), "arms": [i], "workers": 1,
                                  "outer_fold": fold, "resources": request, "size": [rows, width]})
            else:
                bundled.append(i)
        for batch in sizing.task_batches(profile_summary, bundled, workloads, count, limits=limits):
            nworkers = min(count, len(batch))
            devices = nworkers if gpus_per_node > 1 else 1
            queues = sizing.worker_queues(profile_summary, batch, workloads, nworkers)
            tasks.append({
                "dataset_id": dataset_id, "gpus": devices if gpu else 0, "arms": batch,
                "worker_arms": queues, "workers": nworkers,
                "resources": sizing.resources(profile_summary, gpu=gpu, threads=threads,
                                              workers_per_task=nworkers, devices=devices, limits=limits,
                                              worker_rows=[[workloads[i] for i in q] for q in queues],
                                              arm_rows=[workloads[i] for i in batch]),
                "size": [rows, width],
            })
    # Small and cheap first: failures surface before the expensive tasks start.
    tasks.sort(key=lambda t: (t["size"][0] * max(1, t["size"][1]), str(t["dataset_id"])))
    roster = cohort_record(cohort)
    return {
        "version": 2,
        **release,
        "phase": phase,
        **({"feature_set": feature_set} if feature_set is not None else {}),
        **({"b5_revision": b5_revision} if b5_revision is not None else {}),
        "cohort": cohort,
        "decision_model_versions": roster["decision_model_versions"],
        "roster_sha256": roster["roster_sha256"],
        "model": model,
        "route": route,
        "concurrency": concurrency,
        "gpu": gpu,
        "threads_per_worker": threads,
        "arms": arms,
        "tasks": tasks,
        "excluded_arms": excluded,
        "profile_fold": profile_fold,
        **({"profile_runtime": profile_runtime} if profile_runtime is not None else {}),
        "sizing": profile_summary,
    }


def _requested_cpus(cluster, request, *, gpu, devices=1):
    """Buy enough default memory without conflicting CPU and memory directives."""
    limits = allocation_limits(cluster)
    per_core = limits.gpu_mib_per_core if gpu else limits.cpu_mib_per_core
    ceiling = limits.cores_per_gpu * devices if gpu else limits.cpu_node_cores
    memory = request.get("mem_mib") or 0
    cpus = max(request["cpus"], (memory + per_core - 1) // per_core)
    if not 1 <= cpus <= ceiling:
        raise ValueError("CPU or memory request exceeds the selected allocation")
    return cpus


def _tiers(tasks, max_tasks=1000):
    """Keep resource tiers separate and indices below Mindwell's MaxArraySize (1001)."""
    if type(max_tasks) is not int or not 1 <= max_tasks <= 1001:
        raise ValueError("Invalid array length for Mindwell")
    tiers = {}
    for task in tasks:
        r = task["resources"]
        tiers.setdefault((r["time_hours"], r["cpus"], r["mem_mib"] or 0, task.get("gpus", 1)), []).append(task)
    return [tiers[key][start:start + max_tasks] for key in sorted(tiers)
            for start in range(0, len(tiers[key]), max_tasks)]


def _check_feature_scope(body):
    if "b5_revision" in body:
        from decisionlift.core.b5 import fit_version
        from decisionlift.core.registry import semantics_catalog

        revision = body["b5_revision"]
        tasks = semantics_catalog()["datasets"]

        def matches(arm):
            task = tasks.get(arm.get("dataset_id"), {}).get("task_type")
            return (task and arm.get("phase") == "B5" and arm.get("model") == body["model"]
                    and type(arm.get("b5_fit_version")) is int
                    and arm["b5_fit_version"] == revision == fit_version(body["model"], task, arm["training_size"])
                    and arm.get("regression_estimator") == ("ridge" if revision == 3 else None))

        if (body.get("phase") != "B5" or body.get("profile_fold")
                or type(revision) is not int or revision not in (2, 3)
                or not body["arms"] or not all(map(matches, body["arms"]))):
            raise ValueError("Array contains a fit outside the requested B5 revision")
    if "feature_set" in body and (
        body["profile_fold"] or not body["arms"]
        or any(arm["feature_set"] != body["feature_set"] for arm in body["arms"])
    ):
        raise ValueError("Array arms differ from the selected production feature set")


def _check_roster(body):
    """Catch missing plug-ins or changed model versions before fitting any arm."""
    from decisionlift.evaluations.common.design import cohort_record

    if "roster_sha256" in body:
        actual = cohort_record(body["cohort"])
        if any(body[key] != actual[key] for key in ("decision_model_versions", "roster_sha256")):
            raise ValueError("The installed decision models differ from the planned cohort")


def write_plan(body, *, walltime=None):
    from decisionlift.platform.vsc.freeze import check_if_present
    from decisionlift.platform.vsc.scheduling import (
        array_input_paths,
        project_export,
        submission_command,
    )

    _check_feature_scope(body)
    _check_roster(body)
    inputs = array_input_paths()
    frozen = check_if_present()
    if not frozen["frozen"]:
        raise ValueError("Freeze the reviewed source before creating execution manifests")
    environment = body["model"]
    control_id = None
    if body["model"] == "linear":
        # A linear B0 contract can run inside the sealed CPU controller (same reviewed sklearn).
        active = Path(body["route"]["staging_root"]) / paths.PROJECT_NAME / "containers/control.active.json"
        if active.is_file():
            control_id = json.loads(active.read_text(encoding="utf-8"))["container_id"]
        if body["profile_fold"]:
            environment = body.get("profile_runtime") or ("DecisionLift" if control_id else "linear")
            if environment == "DecisionLift" and not control_id:
                raise ValueError("Linear profiling requires the active sealed CPU controller")
    if not body["profile_fold"]:
        from decisionlift.evaluations.common.qualification import (
            PHASE_CONFIGS,
            acceptance_for,
            benchmark_evidence,
        )

        setting = (_review(body) if "b0_release" in body
                   else load_yaml(PHASE_CONFIGS[body["phase"]]).get("gate_acceptance"))
        reviews = {}
        for arm in body["arms"]:
            reviews.setdefault(arm.get("provider"), arm)
        linear_ids = set()
        qualified_images = set()
        largest = max((t.get("gpus", 1) for t in body["tasks"]), default=1)
        # A pinned cohort was checked for every provider in _review above. Its
        # evidence, runtime and full roster are shared. Configured paths can
        # route different providers to different receipts and need separate checks.
        if "b0_release" in body:
            reviews = dict([next(iter(reviews.items()))])
        for provider, arm in reviews.items():
            scope = {"required_cohort": body["cohort"]} if "b0_release" in body else {}
            evidence = benchmark_evidence(acceptance_for(setting, provider), arm, **scope)
            if largest > 1:
                qualified_images.add(evidence[1]["container_id"])
            if body["model"] == "linear":
                linear_ids.add(evidence[1]["container_id"])
        if largest > 1:
            _require_packing(body["model"], largest, frozen, qualified_images)
        if len(linear_ids) > 1:
            raise ValueError("The selected B0 reviews qualify different linear predictor images")
        if control_id and linear_ids == {control_id}:
            environment = "DecisionLift"
    output_phase = "B0" if body["profile_fold"] else body["phase"]
    logs = paths.logs_dir(output_phase)
    logs.mkdir(parents=True, exist_ok=True)
    route = body["route"]
    partition = (
        route["partition"]
        if body["gpu"]
        else ("batch_graniterapids" if route["cluster"] == "mindwell" else "batch")
    )
    submissions = []
    for tier in _tiers(body["tasks"]):
        manifest = {**body, "tasks": tier, "frozen": frozen, "array_inputs": inputs}
        if walltime is not None:
            from decisionlift.platform.vsc.b5_walltime import retime_tier

            manifest = retime_tier(manifest, walltime)
            tier = manifest["tasks"]
        if environment != body["model"]:
            manifest["predictor_environment"] = environment
            manifest["control_container_id"] = control_id
        target = paths.manifests_dir(output_phase) / "arrays" / f"{digest(manifest)}.json"
        write_json(target, manifest)
        request = tier[0]["resources"]
        cpus = _requested_cpus(route["cluster"], request, gpu=body["gpu"], devices=tier[0].get("gpus", 1))
        export = project_export(route.get("durable_root", route["staging_root"]))
        if paths.on_cluster() and paths.REPO_ROOT.name == frozen.get("git_head"):
            export += f",DECISIONLIFT_EXECUTION_ROOT={paths.REPO_ROOT}"
        command = [
            "sbatch",
            "--parsable",
            export,
            f"--clusters={route['cluster']}",
            f"--partition={partition}",
            f"--account={load_yaml('0/scheduling')['account']}",
            f"--array=0-{len(tier) - 1}%{body['concurrency']}",
            f"--cpus-per-task={cpus}",
            f"--time={request['time_hours']}:00:00",
            f"--output={logs}/decisionlift-benchmark_%A_%a.log",
            f"--error={logs}/decisionlift-benchmark_%A_%a.log",
        ]
        if body["gpu"]:
            command.append(f"--gpus-per-node={tier[0].get('gpus', 1)}")
        command += [
            str(paths.REPO_ROOT.resolve() / "scripts/slurm/benchmark_array.slurm")
            if paths.on_cluster() else "scripts/slurm/benchmark_array.slurm",
            str(target),
            digest(manifest),
            environment,
            route["staging_root"],
            output_phase,
        ]
        submissions.append({
            "manifest": str(target),
            "array_tasks": len(tier),
            "arms": sum(len(t["arms"]) for t in tier),
            "workers_per_task": sorted({t["workers"] for t in tier}),
            "resources": {**request, "cpus": cpus},
            "submission_command": shlex.join(submission_command(command, array_inputs=inputs)),
        })
    return {"submissions": submissions, "excluded_arms": body["excluded_arms"], "submitted": False}


def array_item(path, expected, index):
    from decisionlift.platform.vsc.freeze import check_if_present
    from decisionlift.platform.vsc.scheduling import array_input_paths

    if not paths.on_cluster() or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Benchmark arrays require a compute allocation")
    body = json.loads(Path(path).read_text(encoding="utf-8"))
    if digest(body) != expected or body["frozen"] != check_if_present():
        raise ValueError("Array manifest or frozen source changed")
    _check_feature_scope(body)
    if "array_inputs" in body and array_input_paths() != body["array_inputs"]:
        raise ValueError("Wrong array input paths. Use the complete reviewed submission command including env.")
    _check_roster(body)
    if "b0_release" in body:
        _review(body)
    if os.environ.get("SLURM_CLUSTER_NAME") != body["route"]["cluster"]:
        raise ValueError("Array launched on a different cluster")
    if body.get("predictor_environment") == "DecisionLift":
        from decisionlift.platform.vsc.control_runtime import MARKER

        image = os.environ.get("DECISIONLIFT_CONTROL_IMAGE")
        if (not image or not body.get("control_container_id") or
                json.loads((Path(image) / MARKER).read_text(encoding="utf-8"))["container_id"] != body["control_container_id"]):
            raise ValueError("Linear array must run in its recorded sealed CPU controller")
    if body.get("version") != 2 or not 0 <= index < len(body["tasks"]):
        raise ValueError("Invalid array item")
    task = body["tasks"][index]
    return body, task


def worker_environment(base, *, threads, workers, worker, gpu, devices=1):
    """Each worker sees exactly the reviewed thread count, as a single-arm task did."""
    env = {**base, "SLURM_CPUS_PER_TASK": str(threads), "DECISIONLIFT_WORKER_INDEX": str(worker),
           "DECISIONLIFT_WORKERS_PER_DEVICE": str(workers if gpu else 1)}
    if devices > 1:
        visible = base.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if (not gpu or workers != devices or len(visible) != devices or any(not v for v in visible)
                or len(set(visible)) != devices):
            raise RuntimeError("Multi-GPU benchmark requires one unique Slurm-visible device per worker")
        env.update(CUDA_VISIBLE_DEVICES=visible[worker], DECISIONLIFT_WORKERS_PER_DEVICE="1")
    env.update({name: str(threads) for name in THREAD_VARIABLES})
    return env


def _packing_path(model):
    return paths.manifests_dir("B0") / "gpu_packing" / (paths.output_component(model) + ".json")


def _require_packing(model, count, frozen, images):
    report = json.loads(_packing_path(model).read_text(encoding="utf-8"))
    ids = report.get("device_uuids", [])
    if (report.get("status") != "passed" or report.get("model") != model or report.get("freeze") != frozen
            or images != {report.get("container_id")} or not report.get("job_id")
            or len(ids) < count or len(set(ids)) != len(ids) or not all(ids)):
        raise ValueError("Multi-GPU planning needs a matching native B0 device-packing receipt")


def check_device_packing(model):
    """Run one CUDA operation per worker and verify distinct physical devices in the actual image."""
    from decisionlift.platform.vsc.containers import active_identity
    from decisionlift.platform.vsc.freeze import check_if_present

    image, frozen = active_identity(), check_if_present()
    if (os.environ.get("SLURM_CLUSTER_NAME") != "mindwell" or os.environ.get("SLURM_JOB_PARTITION") != "gpu_b200"
            or not os.environ.get("SLURM_JOB_ID") or not frozen.get("frozen")
            or not image or image["provider"] != model):
        raise ValueError("GPU packing requires a frozen native Mindwell B0 predictor allocation")
    n = len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(","))
    if not 2 <= n <= 8:
        raise ValueError("GPU packing qualification needs two to eight allocated GPUs")
    command = [sys.executable, "-c", "import torch; assert torch.cuda.device_count()==1; "
               "assert torch.ones(3,device='cuda').sum().item()==3; "
               "print(torch.cuda.get_device_properties(0).uuid)"]
    processes = []
    try:
        for i in range(n):
            env = worker_environment(dict(os.environ), threads=8, workers=n, worker=i, gpu=True, devices=n)
            processes.append(subprocess.Popen(command, env=env, text=True, stdout=subprocess.PIPE))
        ids = [process.communicate()[0].strip() for process in processes]
        if (any(p.returncode for p in processes) or len(set(ids)) != n or
                any(not value or value == "None" or "\n" in value for value in ids)):
            raise ValueError("Native GPU worker did not report its own unique CUDA device")
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()
    report = dict(status="passed", model=model, device_uuids=ids, freeze=frozen,
                  container_id=image["container_id"], job_id=os.environ["SLURM_JOB_ID"])
    write_json(_packing_path(model), report)
    return report


def _pin_cores(threads, worker):
    """Disjoint cores per worker inside the allocation (Linux); placement only."""
    if not hasattr(os, "sched_getaffinity"):
        return
    allowed = sorted(os.sched_getaffinity(0))
    cores = allowed[worker * threads:(worker + 1) * threads]
    if len(cores) != threads:
        raise RuntimeError("Benchmark worker has too few allocated CPU cores")
    os.sched_setaffinity(0, cores)


def run_arms(body, task, worker=0):
    """Run this worker's share of the task's arms; continue past a failed arm."""
    workers = task["workers"]
    indices = task["worker_arms"][worker] if "worker_arms" in task else task["arms"][worker::workers]
    mine = [body["arms"][i] for i in indices]
    failures = []
    with task_cache():
        for arm in mine:
            try:
                scope = {"outer_fold": task["outer_fold"]} if "outer_fold" in task else {}
                if "b0_release" in body:
                    scope["b0_release"] = body["b0_release"]
                with ExitStack() as stack:
                    if "b5_handoffs" in body and arm.get("encoder"):
                        from decisionlift.platform.vsc.b5_handoff import config, open_slot, prep

                        if prep.shared_control(arm, config()):
                            scope["b5_prepared"] = stack.enter_context(open_slot(body, arm))
                    run_arm(arm, allow_model_runs=True, profile=body["profile_fold"],
                            **({"cohort": body["cohort"]} if "cohort" in body else {}), **scope)
            except Exception as exc:  # run_arm already wrote the failure manifest.
                import traceback

                frames = [(Path(f.filename).name, f.name, f.lineno) for f in traceback.extract_tb(exc.__traceback__)]
                failures.append({"arm": arm, "error_type": type(exc).__name__})
                detail = {}
                if isinstance(exc, sqlite3.Error):
                    # Preserve the driver diagnosis without exposing queries or data.
                    detail = {"sqlite_errorname": getattr(exc, "sqlite_errorname", None),
                              "sqlite_errorcode": getattr(exc, "sqlite_errorcode", None)}
                print(json.dumps({"event": "arm_failed", "error_type": type(exc).__name__, "stack": frames, **detail,
                                  "dataset_id": arm.get("dataset_id"),
                                  "feature_set": arm.get("feature_set"),
                                  "provider": arm.get("provider")}), flush=True)
    return failures


def execute(path, expected, index, worker=None):
    body, task = array_item(path, expected, index)
    threads = body["threads_per_worker"]
    workers = task["workers"]
    if worker is not None:
        if not 0 <= worker < workers:
            raise ValueError("Invalid benchmark worker index")
        _pin_cores(threads, worker)
        if run_arms(body, task, worker):
            raise SystemExit(1)
        return
    if hasattr(os, "sched_getaffinity") and len(os.sched_getaffinity(0)) < threads * workers:
        raise RuntimeError("Benchmark task has too few allocated CPU cores for its worker plan")
    if workers == 1:
        _pin_cores(threads, 0)
        os.environ.update(worker_environment({}, threads=threads, workers=1, worker=0, gpu=body["gpu"]))
        if run_arms(body, task):
            raise SystemExit(1)
        return
    processes = []
    stopping = False

    def stop_workers(*_):
        nonlocal stopping
        stopping = True
        for child in processes:
            if child.poll() is None:
                child.terminate()

    previous = signal.signal(signal.SIGTERM, stop_workers)
    try:
        for w in range(workers):
            if stopping:
                raise SystemExit(128 + signal.SIGTERM)
            processes.append(subprocess.Popen(
                [sys.executable, "-m", "decisionlift.platform.vsc.benchmark_jobs", "--run-manifest", str(path),
                 "--sha256", expected, "--index", str(index), "--worker", str(w)],
                env=worker_environment(dict(os.environ), threads=threads, workers=workers, worker=w,
                                       gpu=body["gpu"], devices=task.get("gpus", 1)),
            ))
            if stopping:  # TERM during Popen, before the child entered the list.
                raise SystemExit(128 + signal.SIGTERM)
        codes = [p.wait() for p in processes]
        if stopping:
            raise SystemExit(128 + signal.SIGTERM)
    except BaseException:
        # A failed launch or interrupted wait must not leave a worker writing
        # after the publisher takes its final snapshot and releases the lease.
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)
    if any(codes):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase")
    parser.add_argument("--cohort", metavar="COHORT", type=cohort_name, default=None)
    parser.add_argument("--model")
    parser.add_argument("--b5-revision", type=int, choices=[2, 3],
                        help="Select current B5 fits by producer (2 for unchanged small budgets, 3 for linear regression)")
    parser.add_argument("--feature-set", help="Plan only this exact input combination for production")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--gpus-per-node", type=int, default=1, help="Pack independent exclusive GPU workers on Mindwell")
    parser.add_argument("--check-gpu-packing", action="store_true")
    parser.add_argument("--workers", type=int, default=None,
                        help="Cap workers per task below the resource-based limit")
    parser.add_argument("--profile-fold", action="store_true")
    parser.add_argument("--b0-release", type=Path,
                        help="Pin a reviewed B0 production release to this manifest without editing study defaults")
    parser.add_argument("--profile-runtime", choices=("DecisionLift", "linear"),
                        help="Select the sealed controller or model image for a linear fold profile")
    parser.add_argument("--walltime-reference", type=Path, help="Reviewed same-hardware B5 timing JSON")
    parser.add_argument("--walltime-sha256", help="Expected SHA-256 of that timing file")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--run-manifest")
    parser.add_argument("--sha256")
    parser.add_argument("--index", type=int)
    parser.add_argument("--worker", type=int, default=None)
    parser.add_argument("--dataset-for-index", action="store_true")
    args = parser.parse_args()
    if ((args.walltime_reference is not None or args.walltime_sha256 is not None)
            and (not args.walltime_reference or not args.walltime_sha256 or not args.write
                 or args.phase != "B5" or args.profile_fold or args.check_gpu_packing
                 or args.run_manifest or args.dataset_for_index)):
        parser.error("Use both walltime flags when writing B5 production manifests")
    if args.b5_revision is not None and (
        args.phase != "B5" or args.profile_fold or args.check_gpu_packing or args.run_manifest or args.dataset_for_index
    ):
        parser.error("--b5-revision applies only when planning B5 production tasks")
    if args.feature_set is not None and (
        args.profile_fold or args.check_gpu_packing or args.run_manifest is not None or args.dataset_for_index
    ):
        parser.error("--feature-set applies only when planning production tasks")
    if args.check_gpu_packing:
        print(json.dumps(check_device_packing(args.model)))
        return
    if args.dataset_for_index:
        _, task = array_item(args.run_manifest, args.sha256, args.index)
        print(task["dataset_id"])
        return
    if args.run_manifest:
        execute(args.run_manifest, args.sha256, args.index, worker=args.worker)
        return
    body = plan(
        args.phase,
        args.model,
        feature_set=args.feature_set,
        b5_revision=args.b5_revision,
        profile=args.profile,
        concurrency=args.concurrency,
        profile_fold=args.profile_fold,
        b0_release=args.b0_release,
        profile_runtime=args.profile_runtime,
        workers=args.workers,
        gpus_per_node=args.gpus_per_node,
        # argparse applies `type` to given values only: resolve an omitted cohort explicitly.
        cohort=cohort_name(args.cohort),
    )
    options = {}
    if args.walltime_reference is not None:
        from decisionlift.platform.vsc.b5_walltime import load_reference

        options["walltime"] = load_reference(args.walltime_reference, args.walltime_sha256, body)
    print(
        json.dumps(
            write_plan(body, **options)
            if args.write
            else {
                **{k: v for k, v in body.items() if k not in ("arms", "tasks")},
                "array_tasks": len(body["tasks"]),
                "workers_per_task": sorted({t["workers"] for t in body["tasks"]}),
                "submitted": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
