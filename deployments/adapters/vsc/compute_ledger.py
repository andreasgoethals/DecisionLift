"""Compute-time ledger from Slurm accounting: GPU-hours and CPU core-hours per stage.

Only compute time is reported (no token or API prices). Every terminal DecisionLift job is
counted once; failed, cancelled and timed-out attempts are kept separately so the paper
can report both the successful cost and the total spent. Run on a VSC login node:

    python -m decisionlift.platform.vsc.compute_ledger --since 2026-10-01 --output PATH.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

FIELDS = ("JobIDRaw", "JobName", "State", "ElapsedRaw", "AllocTRES", "Partition", "Start",
          "End", "Cluster", "SubmitLine")
# Job name -> stage. Names come from scripts/slurm/*.slurm and the dispatcher.
STAGES = (
    ("decisionlift-features", "decision_feature_creation"),
    ("decisionlift-scratch-release", "decision_feature_creation"),
    ("decisionlift-exp0-stage-gpfs", "decision_feature_creation"),
    ("decisionlift-feature-recovery-qa", "decision_feature_creation"),
    ("decisionlift-embeddings", "frozen_embedding_creation"),
    ("decisionlift-exp0-encoder-stage", "frozen_embedding_creation"),
    ("decisionlift-prepare-pca", "fold_pca"),
    ("decisionlift-tar-pca", "tar"),
    ("decisionlift-tar", "tar"),
    ("decisionlift-benchmark", "benchmark"),
    ("decisionlift-dispatch-", "infrastructure"),
    ("decisionlift-scores-", "result_export"),
    ("decisionlift-seal", "result_export"),
    ("decisionlift-paired", "result_export"),
    ("decisionlift-export-", "result_export"),
    ("decisionlift-coverage-", "result_export"),
    ("decisionlift-receipts-", "result_export"),
    ("decisionlift-fold-recheck", "result_export"),
    ("decisionlift-storage-check", "infrastructure"),
    ("decisionlift-b0-prepare-tar", "tar"),
    ("decisionlift-b0-prepare-pca", "fold_pca"),
    ("decisionlift-b0-prepare-probe", "label_trained_classifier"),
    ("decisionlift-b0-", "qualification"),
    ("decisionlift-rq1", "label_free_studies"),  # Job names of Group A jobs before 26-11-2026.
    ("decisionlift-0b-replay", "label_free_studies"),
    ("decisionlift-exp0", "qualification"),
    ("decisionlift-control", "infrastructure"),
    ("decisionlift-container", "infrastructure"),
    ("decisionlift-migration", "infrastructure"),
    ("decisionlift-input-install", "infrastructure"),
    ("decisionlift-stage-tabstar", "infrastructure"),
    # Added 23-11-2026: Group B jobs previously fell through to "other".
    ("decisionlift-prepare-probe", "label_trained_classifier"),
    ("decisionlift-group-b-export", "result_export"),
)
#: The study each stage serves, for per-experiment compute in the study audit.
STAGE_STUDY = {
    "decision_feature_creation": "Feature creation", "frozen_embedding_creation": "Feature creation",
    "qualification": "0 and B0 qualification", "infrastructure": "Infrastructure",
    "fold_pca": "B2 frozen embeddings", "tar": "B3 TAR",
    "label_trained_classifier": "B3 label-trained classifier", "benchmark": "Group B benchmark fits",
    "label_free_studies": "Group A", "result_export": "Result exports", "other": "Other",
}
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY",
            "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REQUEUED"}


def stage_of(name: str) -> str | None:
    name = name.lower()
    if name.startswith("jevpfn-"):  # Slurm preserves the original job name in accounting.
        name = "decisionlift-" + name.partition("-")[2]
    if not name.startswith("decisionlift-"):
        return None
    if re.match(r"decisionlift-b[1-6](?:-|$)", name):
        return "benchmark"
    if re.match(r"decisionlift-a[0-3]?(?:-|$)", name):
        return "label_free_studies"
    if name == "decisionlift-b0":
        return "qualification"
    return next((stage for prefix, stage in STAGES if name.startswith(prefix)), "other")


def _tres(value: str, key: str) -> int:
    match = re.search(rf"(?:^|,){re.escape(key)}=(\d+)", value or "")
    if match:
        return int(match.group(1))
    # Some clusters report only typed resources. Never add them to the generic total.
    if key == "gres/gpu":
        return sum(map(int, re.findall(r"(?:^|,)gres/gpu:[^,=]+=(\d+)", value or "")))
    return 0


def _feature_job(submit_line: str) -> tuple[str | None, str | None]:
    """The extractor script takes the provider first and an optional dataset fourth."""
    try:
        tokens = shlex.split(submit_line or "")
    except ValueError:
        return None, None
    # The grouped GPU launcher runs several datasets under one allocation.
    # Preserve the model total and never assign all of its time to one dataset.
    if _panel_group(tokens, "gpu"):
        return tokens[-5], None
    if _signed_feature_worker(tokens):
        dataset, review = tokens[-4:-2]
        model = review.rsplit("/", 2)[-2]
        if review.endswith(f"/{dataset}.json") and re.fullmatch(r"[a-z0-9_]+", model):
            return model, dataset
        if review.endswith("/pilot-review.json") and "--job-name=DL-p29-ele-seed" in tokens:
            return "elephant_1", dataset
        return None, dataset
    for i, token in enumerate(tokens):
        if token.endswith(("/run.sh", "/worker.sh")) and i + 6 < len(tokens) and tokens[i + 4] == "features":
            dataset, review = tokens[i + 5:i + 7]
            if (review.endswith(("/review.json", f"/{dataset}.json")) and "/" in review
                    and re.fullmatch(r"[a-z0-9_]+", model := review.rsplit("/", 2)[-2])):
                return model, dataset
            if token.endswith("/worker.sh") and _study_worker(token):
                for arg in tokens[:i]:
                    if match := re.fullmatch(r"--job-name=decisionlift-features-([a-z0-9_]+)", arg):
                        return match[1], dataset
        if token.rsplit("/", 1)[-1] == "feature_creation.slurm" and i + 1 < len(tokens):
            return tokens[i + 1], (tokens[i + 4] or None) if i + 4 < len(tokens) else None
    return None, None


def _study_worker(path: str) -> bool:
    """A short alias alone is never evidence of a study allocation."""
    return bool(re.fullmatch(r"/(?:[\w.-]+/)*DecisionLift/qualification/(?:[\w.-]+/)+[\w.-]+\.sh", path)
                and ".." not in path.split("/"))


def _signed_feature_worker(args):
    """The B200 wrapper inserts the worker checksum before its normal arguments."""
    if len(args) < 10:
        return False
    worker, code, root, package, manifest, mode, dataset, review, approval, limit = args[-10:]
    return (mode == "features" and worker == package + "/worker.sh" and _study_worker(worker)
            and package.startswith(root + "/qualification/") and root.endswith("/DecisionLift")
            and review.startswith(root + "/qualification/") and ".." not in review.split("/")
            and all(re.fullmatch(r"[a-f0-9]{64}", s) for s in (code, manifest, approval))
            and re.fullmatch(r"[A-Za-z0-9_]+", dataset) and limit.isdigit() and int(limit) > 0)


def _legacy_qualification(args):
    # Early GPU qualification used the scratch migration tree. Generic run.sh is
    # not sufficient, even when the job has a DL- prefix.
    return any(re.fullmatch(r"/gpfs1/scratch/\d+/vsc\d+/DL-compact-\d{1,2}[a-z]{3}-[0-9a-f]{6}/"
                            r"(?:try\d+/smoke|(?:gpu|pilot|rain|bisonref|qual|xqual)\w+/run)\.sh", arg)
               for arg in args)


def _panel_group(args, phase):
    # group.sh [worker digest] PROJECT PANEL MODEL INDEX PHASE PLAN GROUP
    offset = 9 if phase == "gpu" else 8
    return (len(args) >= offset and args[-offset].endswith("/group.sh") and _study_worker(args[-offset])
            and args[-7].endswith("/DecisionLift") and args[-6].startswith(args[-7] + "/qualification/")
            and re.fullmatch(r"[a-z0-9_]+", args[-5]) and args[-4].isdigit() and args[-3] == phase
            and re.fullmatch(r"[a-f0-9]{64}", args[-2]) and args[-1].isdigit())


def _array_stage(args):
    """Match the frozen array launcher and the content-addressed manifest it consumes.

    A B0 profile can be named after the experiment it profiles. The launcher's
    last argument and the manifest directory identify the actual phase.
    """
    if len(args) < 6:
        return None
    script, manifest, checksum, runtime, root, phase = args[-6:]
    if (not re.fullmatch(r"B[0-6]", phase) or not re.fullmatch(r"[a-f0-9]{64}", checksum)
            or not re.fullmatch(r"[\w][\w.-]*", runtime) or not root.startswith("/")
            or any({"..", "."}.intersection(p.split("/")) for p in (script, manifest, root))):
        return None
    project = r"/(?:[\w.-]+/)*DecisionLift/output/"
    if (re.fullmatch(project + r"manifests/execution_sources/[0-9a-f]{40}/scripts/slurm/benchmark_array\.slurm", script)
            and re.fullmatch(project + rf"B/{phase}/manifests/arrays/{checksum}\.json", manifest)):
        return "qualification" if phase == "B0" else "benchmark"
    return None


def _package_stage(args, name):
    """Read the action from a pinned study package, allowing for the GPU wrapper digest."""
    for i, script in enumerate(args):
        if not script.endswith("/run.sh") or not _study_worker(script):
            continue
        offset = i + 1
        if offset < len(args) and re.fullmatch(r"[a-f0-9]{64}", args[offset]):
            offset += 1
        if len(args) < offset + 4:
            continue
        root, package, action, checksum = args[offset:offset + 4]
        if (not root.endswith("/DecisionLift") or not package.startswith(root + "/qualification/")
                or script != package + "/run.sh" or not re.fullmatch(r"[a-f0-9]{64}", checksum)
                or not package.endswith("-" + checksum[:12])):
            continue
        if action in ("preflight", "input"):
            return "qualification"
        if action in ("shard", "merge", "geometry"):
            return "label_free_studies"
        if action == "pilot" or (action == "run" and re.fullmatch(
                r"dl-p\d+-(?:swap-[pf]|[a-z]+2(?:pilot|x\d+))", name)):
            return "label_free_studies"
    return None


def _recorded_stage(name: str, submit_line: str) -> str | None:
    """Short fixture names are ambiguous. Require the exact study script and matching runtime."""
    stage = stage_of(name)
    name = name.lower()
    if stage is not None or not name.startswith("dl-"):
        return stage
    try:
        args = shlex.split(submit_line)
    except ValueError:
        return None
    if array_stage := _array_stage(args):
        return array_stage
    if not name.startswith("dl-b0-"):
        if not any(_study_worker(arg) for arg in args):
            return "qualification" if _legacy_qualification(args) else None
        if package_stage := _package_stage(args, name):
            return package_stage
        if _signed_feature_worker(args):
            return "decision_feature_creation"
        if name.endswith("-gpu") and _panel_group(args, "gpu"):
            return "decision_feature_creation"
        if name.endswith("-views") and _panel_group(args, "cpu"):
            return "result_export"
        if name.endswith("-seal") and "seal" in args:
            return "result_export"
        if (name.startswith("dl-a0-") or name.endswith(("-replay", "-ordered"))
                or re.fullmatch(r"dl-p\d+-star-a2\w*", name)):
            return "label_free_studies"
        if name.endswith(("-eleq", "-ele-tk", "-plan", "-pilot", "-verify", "-admit")):
            return "qualification"
        return "infrastructure"
    # Expansion fixtures use the same frozen scripts as the initial cohort.
    scripts = r"/DecisionLift/output/manifests/execution_sources/[0-9a-f]{40}/scripts/slurm/"
    model = name.removeprefix("dl-b0-").removeprefix("add-")
    if model == "preflight":
        if (len(args) >= 4 and re.search(scripts + r"B0_preflight\.slurm$", args[-3])
                and re.fullmatch(r"[a-z0-9_]+", args[-1])):
            return "qualification"
        return None
    if (len(args) >= 5 and args[-3:-1] == [model, model]
            and re.fullmatch(r"[a-z0-9_]+", model)
            and re.search(scripts + r"B0_predictor(?:_cpu)?\.slurm$", args[-4])):
        return "qualification"
    return None


def _panel_plan(path: Path):
    """Match the four scheduling lanes split into seven allocations by the frozen group worker."""
    raw = path.read_bytes()
    groups = defaultdict(list)
    seen, datasets = set(), set()
    for line in raw.decode("ascii").splitlines():
        dataset, requests, gpu, cpu, approval, lane_id, seconds = line.split()
        if (lane_id not in {"0", "1", "2", "3"} or dataset in datasets
                or not re.fullmatch(r"[A-Z0-9_]+", dataset) or not re.fullmatch(r"[a-f0-9]{64}", approval)
                or not all(v.isdigit() for v in (requests, gpu, cpu, seconds))):
            raise ValueError(f"Unexpected feature plan in {path.name}")
        lane = int(lane_id)
        group = {0: 4, 1: 5, 3: 6}.get(lane, lane) if lane in seen else lane
        seen.add(lane)
        datasets.add(dataset)
        groups[group].append(dataset)
    return hashlib.sha256(raw).hexdigest(), dict(groups)


def parse_sacct(text: str, *, plans=None) -> list[dict]:
    rows = []
    for line in text.splitlines():
        parts = line.split("|")
        if len(parts) < len(FIELDS):
            continue
        # SubmitLine is last and may itself contain "|".
        record = dict(zip(FIELDS[:-1], parts[: len(FIELDS) - 1], strict=True))
        record["SubmitLine"] = "|".join(parts[len(FIELDS) - 1:])
        stage = _recorded_stage(record["JobName"], record["SubmitLine"])
        state = record["State"].split(" ")[0]
        if stage is None or state not in TERMINAL or not record["ElapsedRaw"].isdigit():
            continue
        seconds = int(record["ElapsedRaw"])
        gpus = _tres(record["AllocTRES"], "gres/gpu")
        cpus = _tres(record["AllocTRES"], "cpu")
        provider, dataset = _feature_job(record["SubmitLine"]) if stage == "decision_feature_creation" else (None, None)
        extra = {}
        if gpus and record["Partition"] == "gpu_b200":
            extra["hardware"] = "b200"
        if stage == "decision_feature_creation" and provider and dataset is None:
            tokens = shlex.split(record["SubmitLine"])
            if _panel_group(tokens, "gpu"):
                plan, group = tokens[-2], int(tokens[-1])
                # Absence of the exact signed plan means unknown coverage, never the full panel.
                extra.update(plan_sha256=plan, group=group, dataset_ids=(plans or {}).get(plan, {}).get(group))
        rows.append({
            **extra, "job_id": record["JobIDRaw"], "cluster": record["Cluster"], "job_name": record["JobName"],
            "stage": stage, "state": state, "partition": record["Partition"],
            "decision_model": provider, "dataset_id": dataset,
            "elapsed_seconds": seconds, "gpus": gpus, "cpus": cpus,
            "gpu_hours": seconds * gpus / 3600, "cpu_core_hours": seconds * cpus / 3600,
            "start": record["Start"], "end": record["End"],
        })
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    """Totals per stage and decision model; successful and all-attempt compute separately."""
    totals = defaultdict(lambda: {"jobs": 0, "successful_jobs": 0, "gpu_hours": 0.0,
                                  "cpu_core_hours": 0.0, "successful_gpu_hours": 0.0,
                                  "successful_cpu_core_hours": 0.0})
    for row in rows:
        item = totals[(row["stage"], row["decision_model"] or "")]
        ok = row["state"] == "COMPLETED"
        item["jobs"] += 1
        item["successful_jobs"] += ok
        for unit in ("gpu_hours", "cpu_core_hours"):
            item[unit] += row[unit]
            item["successful_" + unit] += row[unit] if ok else 0.0
    return [{"stage": stage, "decision_model": model or None, **values}
            for (stage, model), values in sorted(totals.items())]


def unique_jobs(rows: list[dict]) -> list[dict]:
    """Slurm returns allocations that overlap both sides of a time boundary."""
    unique = {}
    for row in rows:
        key = (row["cluster"], row["job_id"], row["start"])
        if unique.setdefault(key, row) != row:
            raise ValueError(f"Conflicting Slurm records for {key}")
    return list(unique.values())


def collect(since: str, clusters=("mindwell", "wice"), *, feature_plans=()) -> list[dict]:
    """Bound each accounting query to 28 days, including on long campaigns."""
    plans = dict(_panel_plan(path) for path in feature_plans)
    instant = datetime.fromisoformat(since)
    if instant.tzinfo is not None:
        raise ValueError("Use a cluster-local date or time for --since")
    start = instant.date()
    first = instant.isoformat() if instant.time() != datetime.min.time() else start.isoformat()
    today = date.today()
    rows = []
    while start <= today:
        stop = start + timedelta(days=28)
        end = stop.isoformat() if stop <= today else "now"
        for cluster in clusters:
            text = subprocess.check_output(
                ["sacct", f"--clusters={cluster}", "--duplicates", "--allocations", "--noheader", "--parsable2",
                 f"--starttime={first}", f"--endtime={end}", "--format=" + ",".join(FIELDS)],
                text=True, timeout=300,
            )
            rows.extend(parse_sacct(text, plans=plans))
        start = stop
        first = start.isoformat()
    return unique_jobs(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", required=True, help="Earliest cluster-local date or time, e.g. 2026-10-01T10:00:00")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--feature-plan", type=Path, action="append", default=[],
                        help="A grouped feature worker's plan.tsv. Repeat for each model.")
    args = parser.parse_args()
    rows = collect(args.since, feature_plans=args.feature_plan)
    from decisionlift.core.utils.serialization import write_json

    write_json(args.output, {"schema": "jevpfn.compute-ledger.v2", "since": args.since,
                             "units": "elapsed wall-clock x allocated GPUs or CPU cores",
                             "summary": summarize(rows), "jobs": rows})
    print(json.dumps({"jobs": len(rows), "output": str(args.output)}))


if __name__ == "__main__":
    main()
