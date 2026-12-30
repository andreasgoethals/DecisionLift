"""Shared safety checks for explicit, quiescent VSC file maintenance."""

import json
import os
import subprocess
from pathlib import Path

from decisionlift.core.utils import paths
from decisionlift.platform.vsc.preflight import storage_policy_failures


def project_consumer(name, directory):
    """Recognise long and abbreviated launchers, including frozen working trees."""
    return (
        name.strip().casefold().startswith(("jevpfn", "decisionlift-", "dl-"))
        or any(part.casefold() in {"decisionlift", "5. decisionlift", "jevpfn", "5. jevpfn"}
               for part in Path(directory).parts)
    )


def require_idle_vsc(*, allow_current=False):
    if not paths.on_cluster() or (os.environ.get("SLURM_JOB_ID") and not allow_current):
        raise RuntimeError("Run maintenance in the VSC login shell, outside a Slurm job")
    from decisionlift.platform.vsc.scheduling import cpu_cluster

    failures = storage_policy_failures(cpu_cluster())
    if failures:
        raise ValueError("; ".join(failures))
    # This checks our own project jobs only. Shared consumers still require separate clearance.
    checkout = paths.REPO_ROOT.resolve()
    # A slow federation query can time out even when no jobs are queued.
    # Discard both listings on timeout. A previous listing could go stale
    # while the other controller is unreachable. Never retry a write.
    for attempt in range(2):
        try:
            return _check_queues(checkout, allow_current, timeout=30 * (attempt + 1))
        except subprocess.TimeoutExpired:
            if attempt:
                raise


def _check_queues(checkout, allow_current, *, timeout):
    active = []
    # --noheader suppresses federation cluster labels too. Query separately so an
    # equal numeric ID on another cluster cannot be mistaken for this allocation.
    for cluster in ("wice", "mindwell"):
        listing = subprocess.check_output(
            ["squeue", "--me", "--clusters=" + cluster, "--noheader", "--format=%i|%j|%Z"],
            text=True,
            timeout=timeout,
        )
        for line in listing.splitlines():
            if not line.strip() or line.startswith("CLUSTER:"):
                continue
            parts = line.strip().split("|", 2)
            if len(parts) != 3:
                raise ValueError("Cannot interpret the scheduler listing; maintenance refused")
            job, name, directory = (p.strip() for p in parts)
            if (
                allow_current
                and job == os.environ.get("SLURM_JOB_ID")
                and cluster == os.environ.get("SLURM_CLUSTER_NAME")
            ):
                continue  # Only the exact maintenance allocation is exempt.
            # Maintenance may itself run from a frozen worktree. A main-checkout
            # or sibling job can still own the same stores, even with a custom name.
            in_checkout = directory.startswith("/") and Path(directory).resolve().is_relative_to(checkout)
            if project_consumer(name, directory) or in_checkout:
                active.append(cluster + ":" + job)
    if active:
        raise RuntimeError(
            "Wait for queued/running DecisionLift jobs before maintenance: " + ", ".join(active)
        )


def reject_links(path):
    """Refuse symlinks/junctions on existing path components before moving or replacing."""
    path = Path(path).absolute()
    for part in (path, *path.parents):
        if part.is_symlink() or getattr(part, "is_junction", lambda: False)():
            raise ValueError(f"Linked maintenance path is not allowed: {part}")
    return path


def evidence_names(root):
    """Match reviewed evidence even after moving a campaign from VSC to another machine."""
    protected = set()
    for path in root.rglob("*.json"):
        # Owners can name receipts freely. Preserve both the receipt and its evidence,
        # including the content-addressed copy used when moving between machines.
        raw = path.read_bytes()
        conventional = path.name.startswith("accepted_") or "accepted" in path.relative_to(root).parts
        if not conventional and b'"evidence"' not in raw and b"\\u" not in raw:
            continue
        try:
            receipt = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            # Unknown references may protect other files. Cleanup must fail closed.
            raise ValueError(f"Cannot verify evidence in {path}") from exc
        if not isinstance(receipt, dict) or not isinstance(receipt.get("evidence"), list):
            continue
        for item in receipt["evidence"]:
            if isinstance(item, dict) and isinstance(item.get("path"), str) and item["path"]:
                name = Path(item["path"].replace("\\", "/")).name
                protected.update((path.name, name))
                if isinstance(item.get("sha256"), str):
                    protected.add(item["sha256"] + Path(name).suffix)
    return protected


def cv_lock_path(path):
    """Reserve both legacy directories and suffixless striped locks for the local workers."""
    return any(a == "results" and b == "cv_locks" for a, b in zip(path.parts, path.parts[1:]))


def protected_output(relative, evidence=()):
    """Preserve signed reviews, reproducibility evidence and irreplaceable stores as a unit."""
    parts, name = relative.parts, relative.name
    if (cv_lock_path(relative) or name in evidence or name.startswith(("accepted_", "frozen_revision"))
            or name.lower().endswith((".sqlite3", ".sqlite", ".db"))
            or name.endswith((".lock", ".pending", ".partial", "-journal", "-wal", "-shm"))
            or {"execution_sources", "execution_freezes", ".git", "launches", "accepted",
                ".publication-history"} & set(parts)
            or any(a == "manifests" and b.startswith("compact-") for a, b in zip(parts, parts[1:]))):
        return True
    # Current and archived releases are evidence. In particular older B5 editions
    # cannot be recreated from the currently accepted regression folds.
    reusable = {
        "tar", "tar_pca", "supervised_probe", "pca", "token_audit", "hosted_ledgers", "group_b",
        "predictions", "evaluation", "outputs", "response_bias", "robustness", "meaning_swap",
        "geometry", "row_benefit", "complementarity", "robustness_archive_audit", "group_a",
    }
    return any(a == "results" and b in reusable for a, b in zip(parts, parts[1:]))
