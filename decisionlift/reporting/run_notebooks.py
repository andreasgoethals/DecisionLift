"""Run every notebook in parallel, then rebuild the two summary documents.

    python -m decisionlift.reporting.run_notebooks                     every notebook in notebooks/
    python -m decisionlift.reporting.run_notebooks --only B/B1
    python -m decisionlift.reporting.run_notebooks --summaries-only    rebuild the two .md files only

    notebooks/<group>/<name>.ipynb                   group: general, A, B (paper/ reserved)
    output/figures/<group>/<name>/*.pdf       written by the notebooks (+ _figures.json)
    output/CAPTIONS.md                all figure captions
    output/All_Results.md                     every notebook's printed summary
    output/[<group>/]<folder>/{logs,manifests,results}/notebook/   _run.json, _report.txt, logs
    output/[<group>/]<exp folder>/manifests/reports.json   pointers into the two documents

Folders and notebook IDs (`<group>/<name>`, e.g. `B/B1`) come from config/structure.yaml.

Each notebook executes in a separate Python subprocess: matplotlib's figure registry must
never be shared between notebooks. Lightweight coordinator threads launch those subprocesses,
avoiding an extra Python process pool and its Windows startup/memory overhead.

REAL JUPYTER KERNELS: each notebook uses the invoking Python environment. Executed
outputs are saved back into its .ipynb, with cell progress printed during execution.

Each notebook draws its own PDFs with FigureSaver. The runner stages them until the
kernel succeeds and publishes only changed files before rebuilding the two documents.

Call run_all() for an automatic CPU and memory budget. Previous runtimes determine launch
order. Results follow the registry. The two Markdown documents are alphabetical.
A notebook must be declared in the registry and live under `notebooks/<group>/`.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from decisionlift.core.platform import allocated_cpus
from decisionlift.core.utils.paths import (
    REPO_ROOT,
    all_results_path,
    captions_path,
    figures_dir,
    layout,
    notebook_artifacts,
    notebook_cache_dir,
    notebook_folder,
    notebook_id,
    notebook_outputs_dir,
    notebook_phase,
    notebook_stem,
    notebooks_dir,
    report_folder,
    report_index_path,
    reports_dir,
)
from decisionlift.core.utils.serialization import file_sha256, write_json
from decisionlift.reporting.notebook_report import atomic_text

#: Per-cell execution timeout; notebook kernels are shut down after failures.
DEFAULT_TIMEOUT = 1800

#: Per-notebook text capture; rich outputs also remain in the source .ipynb.
STDOUT_FILE = "_stdout.txt"


def _available_memory() -> int | None:
    """Bytes immediately available to the process, including Linux cgroup caps."""
    import psutil

    free = []
    with suppress(OSError, NotImplementedError):
        free.append(int(psutil.virtual_memory().available))
    if sys.platform.startswith("linux"):
        for folder, limit, usage in (
            (Path("/sys/fs/cgroup"), "memory.max", "memory.current"),
            (Path("/sys/fs/cgroup/memory"), "memory.limit_in_bytes", "memory.usage_in_bytes"),
        ):
            with suppress(OSError, ValueError):
                free.append(max(0, int((folder / limit).read_text()) - int((folder / usage).read_text())))
    return min(free) if free else None


def _memory_workers() -> int:
    # Each worker runs both nbclient and a kernel. Leave a margin for the host
    # and shared report writer. This is a scheduling estimate, not an OS limit.
    available = _available_memory()
    if available is None:
        return 1
    return max(1, (available - (1 << 30)) // (2 << 30))


def _previous_seconds(name: str) -> float | None:
    """A missing or invalid receipt affects queue order only."""
    try:
        prior = json.loads((notebook_artifacts(name) / "_run.json").read_text(encoding="utf-8"))
        if isinstance(prior, dict) and prior.get("ok") is True and prior.get("name") == name:
            seconds = float(prior["seconds"])
            if math.isfinite(seconds) and seconds > 0:
                return seconds
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        pass
    return None


def _schedule(names, workers):
    if workers == 1 or len(names) <= workers:
        return names
    estimates = {name: _previous_seconds(name) for name in names}
    # Start the longest analyses first. An unseen notebook gets the median
    # duration and equal estimates retain their relative order.
    known = [value for value in estimates.values() if value is not None]
    default = statistics.median(known) if known else 0
    return tuple(sorted(names, key=lambda name: -(estimates[name] or default)))


def worker_count(n_notebooks: int, requested: int | None = None) -> int:
    """Use available CPUs automatically, including affinity and Slurm allocation limits."""
    available = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        # Some hosts expose affinity without allowing it to be queried.
        with suppress(OSError):
            available = min(available, len(os.sched_getaffinity(0)))
    elif os.name == "nt":
        import psutil

        with suppress(psutil.Error, AttributeError, OSError):
            available = min(available, len(psutil.Process().cpu_affinity()))
    available = min(available, allocated_cpus(default=available), _memory_workers())
    if requested is not None and requested < 1:
        raise ValueError("workers must be positive")
    return max(1, min(n_notebooks, available, requested or available))


@dataclass
class NotebookResult:
    name: str
    ok: bool
    seconds: float
    n_figures: int
    error: str = ""


def discover(names: tuple[str, ...] | None = None) -> tuple[str, ...]:
    """Discover `notebooks/<group>/<name>.ipynb` IDs in registry order; accept previous IDs.

    Groups are the registry's `notebook_groups`; a notebook outside them, nested deeper or not
    declared in config/structure.yaml is refused.
    """
    root = notebooks_dir()
    groups = layout().notebook_groups
    ids = [n.id for n in layout().notebooks]
    found, stray = [], []
    for p in root.rglob("*.ipynb"):
        relative = p.relative_to(root)
        if ".ipynb_checkpoints" in relative.parts:
            continue
        notebook = relative.with_suffix("").as_posix()
        if len(relative.parts) != 2 or relative.parts[0] not in groups or notebook not in ids:
            stray.append(relative.as_posix())
        else:
            found.append(notebook)
    if stray:
        raise ValueError("Notebooks must be registered in config/structure.yaml as "
                         f"notebooks/<group>/<name>.ipynb ({', '.join(groups)}); found {sorted(stray)}")
    found = tuple(sorted(found, key=ids.index))
    if not names:
        return found
    selected = []
    for name in names:
        notebook_phase(name)  # Reject absolute paths and traversal before resolution.
        matches = [
            n
            for n in found
            if n in {name, notebook_id(name)}
            or notebook_stem(n) == name
            or (
                "/" in name
                and notebook_phase(n) == notebook_phase(name)
                and notebook_stem(n) == notebook_stem(name)
            )
        ]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous notebook {name}; use folder/name: {matches}")
        selected.append(matches[0] if matches else name)
    return tuple(dict.fromkeys(selected))


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def _unfinished(name: str, reason: str, *, status: str = "FAILED") -> NotebookResult:
    """Supersede the old receipt even if no kernel or report could be started."""
    write_json(notebook_artifacts(name) / "_run.json",
               {"name": name, "ok": False, "status": status, "reason": reason})
    atomic_text(reports_dir(name), f"{status}: {name}\n{reason}")
    return NotebookResult(name, False, 0.0, 0, reason)


def _caption_hashes(name: str) -> dict[str, str | None]:
    """The two outputs that an interactive kernel can attest to before exiting."""
    manifest = figures_dir(name) / "_figures.json"
    report = reports_dir(name)
    if manifest.is_symlink() or report.is_symlink():
        raise ValueError("Linked notebook output")
    return {"report": file_sha256(report), "manifest": file_sha256(manifest) if manifest.is_file() else None}


def _output_hashes(name: str) -> dict[str, str | None]:
    """Bind the executed file, its captured report and the ordered PDF inventory."""
    return {"notebook": file_sha256(notebooks_dir() / f"{name}.ipynb"), **_caption_hashes(name)}


def record_interactive_completion(name: str) -> None:
    """Refresh captions after a failed batch without certifying a saved notebook."""
    receipt = notebook_artifacts(name) / "_run.json"
    if not receipt.is_file() or receipt.is_symlink():
        return
    try:
        run = json.loads(receipt.read_bytes())
    except ValueError:
        return
    if isinstance(run, dict) and run.get("name") == name and run.get("ok") is False:
        run["interactive_sha256"] = _caption_hashes(name)
        write_json(receipt, run)


def _current_figures(name: str) -> bool:
    """Check separately scheduled producers without relying on file timestamps."""
    from decisionlift.reporting.figures import read_manifest

    receipt = notebook_artifacts(name) / "_run.json"
    try:
        before = receipt.read_bytes()
        run = json.loads(before)
        if run.get("name") != name or run.get("ok") is not True:
            return False
        if run.get("output_sha256") != _output_hashes(name):
            return False
        entries = read_manifest(name)
        if not entries:
            return False
        for item in entries:
            stem = item["stem"]
            path = figures_dir(name) / f"{stem}.pdf"
            if (path.parent != figures_dir(name) or path.is_symlink()
                    or not path.is_file() or file_sha256(path) != item.get("sha256")):
                return False
        return before == receipt.read_bytes()
    except (OSError, KeyError, TypeError, AttributeError, ValueError):
        return False


def _missing_producers() -> list[str]:
    from decisionlift.core.utils.config import load_yaml

    producers = {row["notebook"] for row in load_yaml("paper_figures")["figures"] if row.get("figures")}
    return sorted(n for n in producers if n != "general/4_synthesis" and not _current_figures(n))


def run_one(
    name: str, timeout: int = DEFAULT_TIMEOUT, scratch: str | None = None
) -> NotebookResult:
    """Execute one actual notebook, persist outputs and stream compact progress."""
    from decisionlift.reporting.figures import read_manifest

    started = time.monotonic()
    if name not in {entry.id for entry in layout().notebooks}:
        name = discover((name,))[0]
    nb_path = notebooks_dir() / f"{name}.ipynb"
    if not nb_path.is_file():
        return _unfinished(name, f"{nb_path} not found")
    if name == "general/4_synthesis" and (missing := _missing_producers()):
        return _unfinished(name, "Missing or stale figure producers. Rerun " + ", ".join(missing),
                           status="SKIPPED")
    out_dir = figures_dir(name)
    log_dir = notebook_artifacts(name, kind="logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    text_path = log_dir / STDOUT_FILE
    stderr_path = log_dir / "stderr.log"
    _unfinished(name, "Previous report superseded.", status="RUNNING")
    failure = log_dir / "_failure.txt"
    command = [
        sys.executable,
        "-X",
        "utf8",
        "-u",
        "-m",
        "decisionlift.reporting.execute_notebook",
        str(nb_path),
        "--root",
        str(REPO_ROOT),
        "--capture",
        str(text_path),
        "--failure",
        str(failure),
        "--timeout",
        str(timeout),
        "--figure-owner",
        name,
    ]
    # Kernel execution has a per-cell timeout and emits a heartbeat during long cells.
    # stderr goes directly to disk, avoiding pipe deadlocks and retaining full diagnostics.
    with (
        stderr_path.open("w", encoding="utf-8") as errors,
        subprocess.Popen(
            command,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
            encoding="utf-8",
            env={
                **os.environ,
                "DECISIONLIFT_DEFER_SUMMARIES": "1",
                "DECISIONLIFT_NOTEBOOK_SCRATCH": scratch or str(notebook_cache_dir()),
                "PYTHONIOENCODING": "utf-8",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "VECLIB_MAXIMUM_THREADS": "1",
                "BLIS_NUM_THREADS": "1",
                "POLARS_MAX_THREADS": "1",
                "ARROW_NUM_THREADS": "1",
                "RAYON_NUM_THREADS": "1",
            },
        ) as proc,
    ):
        for line in proc.stdout:
            print(line.rstrip(), flush=True)
        returncode = proc.wait()
    seconds = time.monotonic() - started
    stderr = stderr_path.read_text(encoding="utf-8")
    n_figs = len(read_manifest(name)) if not returncode else 0
    tail = "\n".join(stderr.strip().splitlines()[-12:]) if returncode else ""
    if returncode:
        atomic_text(reports_dir(name), f"FAILED: {name}\n{tail}")
    elif reports_dir(name).read_text(encoding="utf-8").startswith("RUNNING:"):
        atomic_text(reports_dir(name), text_path.read_text(encoding="utf-8"))
    write_json(
        notebook_artifacts(name) / "_run.json",
        {
            "name": name,
            "ok": returncode == 0,
            "seconds": seconds,
            "interpreter": sys.executable,
            "notebook": str(nb_path),
            "failure": str(failure) if returncode else None,
            "full_stdout": str(text_path),
            "full_stderr": str(stderr_path),
            "full_report": str(reports_dir(name)),
            "figures": str(out_dir),
            "output_sha256": _output_hashes(name) if not returncode else None,
        },
    )
    print(
        f"[{name}] {'OK' if returncode == 0 else 'FAILED'}: {seconds:.1f}s, {n_figs} figures",
        flush=True,
    )
    return NotebookResult(name, returncode == 0, seconds, n_figs, tail)


# ---------------------------------------------------------------------------
# The two summary documents
# ---------------------------------------------------------------------------


def _experiment_folders(notebooks: tuple[str, ...]) -> set[str]:
    """Experiment folders (general/0, A/A1, ...) with notebooks; each gets a report index."""
    return {notebook_folder(name) for name in notebooks
            if notebook_folder(name) in layout().folders and report_folder(notebook_folder(name))}


def _captured_text(name: str) -> str:
    path = reports_dir(name)
    if not path.is_file():
        path = notebook_artifacts(name, kind="logs") / STDOUT_FILE
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def write_captions(notebooks: tuple[str, ...]) -> Path:
    """ONE CAPTIONS.md for the project, grouped by notebook ID.

    Built from each `_figures.json`, so it regenerates from disk after an interactive run. A
    figure with no caption gets a loud placeholder rather than being skipped — a gap should be
    visible in the document meant to contain it.
    """
    from decisionlift.reporting.figures import read_manifest

    lines = [
        "# Figure captions",
        "",
        "Generated by `python -m decisionlift.reporting.run_notebooks`. Sorted by notebook ID, figures in",
        "the order that notebook drew them. Caption text is passed to",
        "`FigureSaver.save(..., caption=...)` in the notebook — edits here are overwritten.",
        "",
        "Captions describe the data, axes and summaries. Place each caption below its figure.",
        "",
        "Use the PDFs at their saved widths. Short results figures use one column (3.25 inches)",
        "or two columns (6.75 inches). Diagnostic panels use the study’s A4 layout.",
        "",
    ]
    for name in sorted(notebooks):
        lines += [f"## {name}", ""]
        receipt = notebook_artifacts(name) / "_run.json"
        if receipt.is_file():
            try:
                run = json.loads(receipt.read_bytes())
                finished = not receipt.is_symlink() and (run.get("ok") is True or (
                    run.get("ok") is False and run.get("name") == name
                    and run.get("interactive_sha256") and run["interactive_sha256"] == _caption_hashes(name)
                ))
            except (AttributeError, ValueError, OSError):
                finished = False
            if not finished:
                lines += ["_Latest run incomplete. Previous captions withheld._", ""]
                continue
        entries = read_manifest(name)
        if not entries:
            lines += ["_No figures produced._", ""]
            continue
        for e in entries:
            lines.append(f"**{e['stem']}** — `{e['name']}`")
            lines.append("")
            lines.append(e["caption"] or "> MISSING CAPTION. Add one at the `save()` call.")
            lines.append("")
    path = captions_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    from decisionlift.reporting.execute_notebook import portable_report

    atomic_text(path, portable_report("\n".join(lines), REPO_ROOT))
    return path


def write_all_results(notebooks: tuple[str, ...]) -> Path:
    """Every notebook's printed summary, concatenated. The shape is fixed:

    one block per notebook, **sorted alphabetically by notebook name**; each block is that
    notebook's printed summary **verbatim**, not a rewrite; and that summary follows the
    notebook's own section order, so the file and the notebook read the same way round.

    Verbatim matters: the moment this file paraphrases, the two disagree and the notebook wins —
    but this file is the one anybody actually reads.
    """
    names = tuple(sorted(notebooks))
    lines = [
        "# All Results",
        "",
        "Every notebook's printed summary, with local paths and account names redacted, in alphabetical",
        "order. Each block follows that notebook's own section order.",
        "Generated by `python -m decisionlift.reporting.run_notebooks`.",
        "",
    ]
    for name in names:
        text = _captured_text(name).strip()
        lines += ["---", "", f"## {name}", "", "```", text or "(no output captured)", "```", ""]
    path = all_results_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    from decisionlift.reporting.execute_notebook import portable_report

    atomic_text(path, portable_report("\n".join(lines), REPO_ROOT))
    for group in sorted(_experiment_folders(notebooks)):
        members = tuple(name for name in names if notebook_folder(name) == group)
        # No per-folder report copies: each experiment folder (e.g. B/B1) indexes the
        # project documents and its notebook's own complete `_report.txt` and figures.
        write_json(
            report_index_path(group),
            {
                "full_project_report": str(path),
                "captions": str(captions_path()),
                "figures": {name: str(figures_dir(name)) for name in members},
                "notebooks": {name: str(reports_dir(name)) for name in members},
            },
        )
    return path


# ---------------------------------------------------------------------------
# The one entry point
# ---------------------------------------------------------------------------


def run_all(
    notebooks: tuple[str, ...] | None = None,
    max_workers: int | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    rebuild_reports: bool = True,
) -> list[NotebookResult]:
    """Execute every selected notebook once with its own fresh kernel.

    Independent work starts longest first. The final synthesis reads the other
    notebooks' PDFs, so it only runs after they all succeed. The default writes
    one combined report and one caption index after the workers have stopped.
    """
    names = discover(notebooks)
    if not names:
        return []
    synthesis = "general/4_synthesis"
    tasks = tuple(n for n in names if n != synthesis)
    workers = worker_count(len(tasks), max_workers)
    completed = {}

    def execute(name):
        try:
            return run_one(name, timeout, scratch)
        except Exception as exc:
            # One failed kernel launch should not discard other completed runs.
            message = f"{type(exc).__name__}: {exc}"
            return _unfinished(name, message)

    with tempfile.TemporaryDirectory(prefix="decisionlift-run-") as scratch:
        order = _schedule(tasks, workers)
        if workers == 1:
            for name in order:
                completed[name] = execute(name)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(execute, name): name for name in order}
                for future in as_completed(futures):
                    completed[futures[future]] = future.result()
        if synthesis in names:
            failed = [n for n in tasks if not completed[n].ok]
            if failed:
                reason = "Skipped because these notebooks failed: " + ", ".join(failed)
                completed[synthesis] = _unfinished(synthesis, reason, status="SKIPPED")
            else:
                completed[synthesis] = execute(synthesis)

    if rebuild_reports:
        _summaries(tuple(dict.fromkeys((*discover(), *names))))
    return [completed[name] for name in names]


def _summaries(names):
    from decisionlift.core.utils.locking import file_lock

    with file_lock(notebook_outputs_dir() / ".reports.lock"):
        return write_captions(names), write_all_results(names)


def summarise(results: list[NotebookResult]) -> str:
    if not results:
        return "No notebooks found in notebooks/."
    lines = ["", "=" * 74, "NOTEBOOK RUN SUMMARY", "=" * 74]
    for r in results:
        lines.append(
            f"  {'OK    ' if r.ok else 'FAILED'} {r.name:<32} "
            f"{r.seconds:6.1f}s  {r.n_figures:2d} figures"
        )
        if not r.ok:
            lines += [f"           {line}" for line in r.error.splitlines()]
    ok = sum(1 for r in results if r.ok)
    lines += [
        "",
        f"{ok}/{len(results)} notebooks OK, {sum(r.n_figures for r in results)} figures",
        f"  figures   -> {figures_dir()}",
        f"  captions  -> {captions_path()}",
        f"  summaries -> {all_results_path()}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point. `--summaries-only` exists because both documents are built from what the notebooks
# left on disk (`_figures.json`), so after an interactive Jupyter session they can be regenerated
# without executing anything.
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--only", nargs="+", metavar="STEM", help="notebook stems to run")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="cap the automatic CPU, memory and notebook worker limit",
    )
    parser.add_argument(
        "--timeout", type=int, default=DEFAULT_TIMEOUT, help="timeout in seconds per notebook cell"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--defer-summaries", action="store_true",
        help="delay combined reports until one final --summaries-only pass",
    )
    mode.add_argument(
        "--summaries-only",
        action="store_true",
        help="rebuild both documents from disk, run nothing",
    )
    args = parser.parse_args(argv)

    names = discover(tuple(args.only) if args.only else None)
    if not names:
        print("No notebooks found in notebooks/.")
        return 0

    if args.summaries_only:
        captions, reports = _summaries(tuple(dict.fromkeys((*discover(), *names))))
        print(f"  captions  -> {captions}")
        print(f"  summaries -> {reports}")
        return 0

    print(
        f"Running {len(names)} notebook(s) with {worker_count(len(names), args.workers)} parallel processes: {', '.join(names)}",
        flush=True,
    )
    results = run_all(names, max_workers=args.workers, timeout=args.timeout, rebuild_reports=not args.defer_summaries)
    print(summarise(results))
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
