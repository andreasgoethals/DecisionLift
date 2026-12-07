"""Identify recoverable probe folds from a sealed Slurm array without repeating successful work."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

OUTER_FOLDS = 5
RECOVERABLE = frozenset({"TIMEOUT", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL"})


def fold_task(scope: Path, checksum: str, index: int, *, dataset: str | None = None, encoder: str | None = None) -> tuple[str, str, int]:
    """Resolve the original dataset-major, encoder-major, outer-fold array index."""
    data = scope.read_bytes()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError("Original probe submission scope checksum differs")
    spec = json.loads(data)
    datasets, encoders = spec["datasets"], spec["encoders"]
    for entries in (datasets, encoders):
        if (not isinstance(entries, list) or not entries or len(entries) != len(set(entries))
                or any(not isinstance(item, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", item) for item in entries)):
            raise ValueError("Invalid dataset or encoder list in original probe scope")
    if dataset is not None or encoder is not None:
        if dataset not in datasets or encoder not in encoders or not 0 <= index < OUTER_FOLDS:
            raise ValueError("Invalid dataset, encoder or fold for a per-pair probe array")
        return dataset, encoder, index
    if not 0 <= index < OUTER_FOLDS * len(datasets) * len(encoders):
        raise ValueError(f"Probe index outside original array: {index}")
    pair, fold = divmod(index, OUTER_FOLDS)
    dataset, encoder = divmod(pair, len(encoders))
    return datasets[dataset], encoders[encoder], fold


def accounting_rows(text: str, job_id: str, single_index: int | None = None) -> dict[int, tuple[str, str]]:
    """Read only allocation rows for the exact array or standalone replacement."""
    job = re.fullmatch(r"(\d+)(?:_(\d+))?", job_id)
    if not job:
        raise ValueError("Expected a numeric Slurm job ID or exact array element")
    lines = text.splitlines()
    child = job.group(2)
    if child is not None:
        # A retry may be a 0..4 array whose element belongs to a different global index.
        if single_index is None:
            single_index = int(child)
        expression = re.compile(re.escape(job_id))
    elif single_index is None:
        expression = re.compile(re.escape(job_id) + r"_(\d+)")
    elif any(re.match(rf"^{job_id}_\d+\|", line.strip()) for line in lines):
        expression = re.compile(rf"{job_id}_{single_index}")
    else:
        expression = re.compile(re.escape(job_id))
    rows = {}
    for line in lines:
        parts = line.strip().split("|")
        match = expression.fullmatch(parts[0].strip())
        if match:
            if len(parts) < 3 or not parts[1].strip():
                raise ValueError(f"Incomplete accounting row for {parts[0]}")
            index = single_index if single_index is not None else int(match.group(1))
            if index in rows:
                raise ValueError(f"Duplicate accounting row for {parts[0]}")
            rows[index] = (parts[1].strip().split()[0].rstrip("+"), parts[2].strip())
    if single_index is not None and not rows:
        raise ValueError(f'No accounting record for probe retry {job_id}, original task {single_index}')
    return rows


def required_retries(original: dict, attempts: dict, count: int) -> list[int]:
    """Use the latest confirmed attempt per fold. Unexpected terminal states require review."""
    if set(original) != set(range(count)) or attempts.keys() - original.keys():
        raise ValueError("Incomplete or unexpected probe accounting")
    remaining = []
    for index in range(count):
        state = original[index]
        if index in attempts:
            if state[0] not in RECOVERABLE:
                raise ValueError(f"Unexpected second attempt for original fold {index} in state {state}")
            state = attempts[index]
        if state == ("COMPLETED", "0:0"):
            continue
        if state[0] not in RECOVERABLE:
            raise ValueError(f"Probe index {index} needs review: {state}")
        remaining.append(index)
    return remaining


def afterok_dependencies(value: str) -> set[str]:
    """Extract exact job IDs from Slurm's dependency display, including whole-array aliases."""
    jobs = set()
    for clause in value.split(","):
        if not clause.startswith("afterok:"):
            raise ValueError(f"Unexpected Slurm dependency: {clause}")
        for token in clause[len("afterok:"):].split(":"):
            match = re.fullmatch(r"(\d+(?:_\d+)?)(?:_\*)?(?:\([^()]*\))?", token)
            if not match:
                raise ValueError(f"Unrecognised Slurm dependency ID: {token}")
            jobs.add(match.group(1))
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("index", type=int)
    parser.add_argument("--dataset")
    parser.add_argument("--encoder")
    args = parser.parse_args()
    print(*fold_task(args.scope, args.sha256, args.index, dataset=args.dataset, encoder=args.encoder), sep="|")


if __name__ == "__main__":
    main()
