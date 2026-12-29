"""Saving figures. One folder per notebook under the one `figures/` folder, one PDF per
figure. Batch runs publish a checked set after the final cell succeeds.

    output/figures/<notebook>/01_<name>.pdf   the figure — vector, for the paper
    output/figures/<notebook>/_figures.json   ordered captions (-> CAPTIONS.md)

PDF ONLY. Figures use A4 dimensions from `decisionlift/reporting/style.py`; dense audits are split
across panels rather than shrinking labels below the print-size minimum.
PDF text is embedded as TrueType. The notebook *displays* each figure inline, so a reader sees them by
scrolling the notebook — there is no second raster copy on disk to go stale.

THE NOTEBOOK SAVES ITS OWN FIGURES, not the runner: a runner that captures them on the notebook's
behalf only works inside the runner, so *Run All* in Jupyter — where figures are actually iterated
on — produces nothing, and the two paths silently disagree.

Only PDFs with matching hashes in this notebook's previous manifest can be retired.
Legacy, changed and unrecognised files are preserved, even on a name collision.

THE NUMBERED PREFIX makes alphabetical order equal drawing order, so `CAPTIONS.md` is rebuildable
from disk without re-executing anything.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt

from decisionlift.core.utils.files import (
    ReplacementBlocked,
    atomic_output,
    atomic_replace,
    staging_directory,
    staging_parent,
)
from decisionlift.core.utils.paths import figures_dir, notebook_outputs_dir
from decisionlift.core.utils.serialization import file_sha256
from decisionlift.reporting.notebook_report import atomic_text, record_figure

#: Vector already, but heatmaps and scatter clouds inside a PDF rasterise, so it still needs a
#: print DPI.
DPI = 300

MANIFEST = "_figures.json"


def manifest_path(notebook: str) -> Path:
    return figures_dir(notebook) / MANIFEST


def read_manifest(notebook: str) -> list[dict]:
    """What this notebook drew last time it ran, in order. `[]` if it never has."""
    return _entries(manifest_path(notebook))


def _entries(path: Path) -> list[dict]:
    if path.is_symlink() or not path.is_file():
        return []
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        return rows if isinstance(rows, list) and all(isinstance(row, dict) for row in rows) else []
    except (UnicodeError, json.JSONDecodeError):
        # A run killed mid-write leaves truncated JSON. That is a missing manifest, not a crash:
        # the figures are still on disk and the next run rewrites it.
        return []


def _owned(folder: Path) -> dict[Path, str]:
    return {
        folder / f"{stem}.pdf": row["sha256"]
        for row in _entries(folder / MANIFEST)
        if isinstance(stem := row.get("stem"), str) and re.fullmatch(r"\d{2,}_[\w-]+", stem)
        and isinstance(row.get("sha256"), str)
    }


def _unchanged(path: Path, sha: str | None) -> bool:
    return bool(sha) and not path.is_symlink() and path.is_file() and file_sha256(path) == sha


def clear(notebook: str) -> int:
    """Retire only this notebook's unchanged generated figures and its manifest."""
    folder = _safe_folder(notebook)
    if not folder.is_dir():
        return 0
    removed = 0
    for path, digest in _owned(folder).items():
        if _unchanged(path, digest):
            path.unlink()
            removed += 1
    manifest = folder / MANIFEST
    if not manifest.is_symlink() and manifest.is_file():
        manifest.unlink()
        removed += 1
    return removed


def _run_destination(folder: Path) -> Path:
    """A kernel can stage only the configured notebook's output in managed scratch."""
    binding = os.environ.get("DECISIONLIFT_FIGURE_STAGE")
    if not binding:
        return folder
    target, workspace = map(Path, json.loads(binding))
    if (target != folder or not workspace.is_absolute()
            or workspace.resolve(strict=True) != workspace or not workspace.is_dir()
            or workspace.parent != staging_parent(folder) or not workspace.name.startswith(".export-")):
        raise ValueError("Invalid notebook figure workspace")
    return workspace


@contextmanager
def staged_figures(notebook: str):
    """Give the kernel a private folder. Commit only after a complete, verified run."""
    folder = _safe_folder(notebook)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / MANIFEST
    if manifest.is_symlink():
        raise ValueError("Linked figure manifest")
    previous = file_sha256(manifest) if manifest.is_file() else None
    with staging_directory(folder) as stage:
        def publish():
            if not (stage / MANIFEST).exists():
                return  # A notebook without a saver does not own any PDFs.
            _safe_folder(notebook)
            if manifest.is_symlink() or previous != (file_sha256(manifest) if manifest.is_file() else None):
                raise FileExistsError("Figure inventory changed during execution")
            _publish_figures(stage, folder)

        yield {**os.environ, "DECISIONLIFT_FIGURE_STAGE": json.dumps([str(folder), str(stage)])}, publish


def _publish_figures(stage: Path, folder: Path) -> None:
    """Verify all bytes and destinations before replacing the first published file."""
    manifest = stage / MANIFEST
    if manifest.is_symlink():
        raise ValueError("Linked figure manifest")
    text = manifest.read_text(encoding="utf-8")
    rows = json.loads(text)
    incoming, existing = _owned(stage), _owned(folder)
    if (not isinstance(rows, list) or len(rows) != len(incoming)
            or set(stage.iterdir()) != {*incoming, manifest}
            or any(not _unchanged(p, sha) for p, sha in incoming.items())):
        raise ValueError("Invalid staged figure inventory")

    changed = {}
    for source, digest in incoming.items():
        target = folder / source.name
        if os.path.lexists(target) and not _unchanged(target, existing.get(target)):
            raise FileExistsError(f"Unmanaged or edited figure: {target}")
        if not _unchanged(target, digest):
            changed[target] = source

    # Back up changed PDFs in the same disposable workspace. Late file locks or
    # a failed manifest write must not leave the old inventory pointing at new bytes.
    written, retired = {}, {}
    current = {folder / p.name for p in incoming}
    try:
        for target, source in changed.items():
            backup = None
            if os.path.lexists(target):
                backup = stage / f"prior-{target.name}"
                shutil.copyfile(target, backup)
                if (not _unchanged(backup, existing.get(target))
                        or not _unchanged(target, existing.get(target))):
                    raise FileExistsError(target)
                atomic_replace(source, target)
            elif os.name == "nt":
                os.rename(source, target)
            else:
                os.link(source, target)
            written[target] = backup
        # A PDF held open by a viewer may be impossible to retire on Windows.
        # Move obsolete, still-owned files before committing the new inventory.
        for target, digest in existing.items():
            if target not in current and _unchanged(target, digest):
                backup = stage / f"retired-{target.name}"
                atomic_replace(target, backup)
                retired[target] = backup
                if not _unchanged(backup, digest):
                    raise FileExistsError(target)
        atomic_text(folder / MANIFEST, text)
    except BaseException:
        try:
            try:
                _restore_figures(written, incoming, changed)
            finally:
                for target, backup in retired.items():
                    if os.path.lexists(target) or not _unchanged(backup, existing[target]):
                        raise FileExistsError(target)
                    if os.name == "nt":
                        os.rename(backup, target)
                    else:
                        os.link(backup, target)
        except OSError as exc:
            raise ReplacementBlocked(f"Check the figure recovery folder at {stage}") from exc
        raise


def _restore_figures(written: dict, incoming: dict, changed: dict) -> None:
    for target, backup in reversed(written.items()):
        if not _unchanged(target, incoming[changed[target]]):
            raise FileExistsError(target)
        if backup is None:
            target.unlink()
        else:
            atomic_replace(backup, target)


def _save_pdf(fig: plt.Figure, path: Path, previous: str | None = None) -> None:
    # Matplotlib restores a missing layout engine from rcParams after saving. Keep a
    # hand-positioned diagram manual for the subsequent inline display as well.
    with BytesIO() as data:
        with plt.rc_context({"figure.constrained_layout.use": False, "figure.autolayout": False}):
            fig.savefig(data, format="pdf", dpi=DPI, metadata={"CreationDate": None})
        if _unchanged(path, previous):
            if hashlib.sha256(data.getbuffer()).hexdigest() == previous:
                return
            with atomic_output(path) as tmp:
                tmp.write_bytes(data.getbuffer())
                if not _unchanged(path, previous):
                    raise FileExistsError(path)
        else:
            with path.open("xb") as stream:
                stream.write(data.getbuffer())


class FigureSaver:
    """Saves every figure of ONE notebook, in order, with its caption.

    Construct it in the notebook's setup cell, before anything is drawn:

        from decisionlift.reporting import figures, style
        style.apply()
        save = figures.FigureSaver("example_analysis")   # clears its own folder here

        fig, ax = plt.subplots()
        ...
        save(fig, "target_distribution",
             caption="Histogram of the target, 40 bins, n = 12,043.")

    THE CAPTION IS THE PAPER'S CAPTION. Write it to be pasted straight under the figure in the
    manuscript: pure description — what is plotted, on what axes, from how much data. No
    interpretation, no conclusion. The argument goes in the body text, and a caption that argues has
    to be rewritten when the argument changes.

    Passed at save time rather than kept in a central registry, so a caption lives next to the
    figure it describes and cannot go stale when that figure is renamed.
    """

    def __init__(self, notebook: str, *, clear_first: bool = True) -> None:
        self.notebook = notebook
        self.folder = _safe_folder(notebook)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._destination = _run_destination(self.folder)
        #: `clear_first=False` is for one case only: re-running a single cell mid-session without
        #: wiping what the earlier cells wrote. Never pass it in the setup cell.
        manifest = self._destination / MANIFEST
        if clear_first:
            if self._destination == self.folder:
                clear(notebook)
            else:
                with manifest.open("x", encoding="utf-8") as stream:
                    stream.write("[]")
        self.entries: list[dict] = [] if clear_first else _entries(manifest)

    def __call__(self, fig: plt.Figure, name: str, caption: str = "", **kwargs) -> Path:
        return self.save(fig, name, caption=caption, **kwargs)

    def save(self, fig: plt.Figure, name: str, *, caption: str = "") -> Path:
        """Write `<NN>_<name>.pdf` and record the caption.

        The figure is left open so it still displays in Jupyter — that inline render is the only
        raster copy there is, and the interactive run has to look the same as the runner's.
        """
        if not caption.strip():
            raise ValueError("Every figure requires a descriptive caption.")
        _safe_folder(self.notebook)
        index = len(self.entries) + 1
        stem = f"{index:02d}_{_slug(name)}"
        path = self._destination / f"{stem}.pdf"
        _guard(path, self._destination)
        _save_pdf(fig, path)
        self.entries.append(
            {"index": index, "stem": stem, "name": name, "caption": caption.strip(), "sha256": file_sha256(path)}
        )
        # Rewritten after every figure, so a notebook that dies halfway still has a manifest
        # describing the figures it did produce.
        atomic_text(
            self._destination / MANIFEST, json.dumps(self.entries, indent=2),
        )
        record_figure(fig, name, caption)
        return path

    def summary(self) -> str:
        """What was saved, for the notebook's final `print` — so `All_Results.md` says what the run
        drew, not only what it computed."""
        if not self.entries:
            return f"{self.notebook}: no figures saved."
        lines = [f"{self.notebook}: {len(self.entries)} figures -> {self.folder}"]
        for e in self.entries:
            lines.append(f"  {e['index']:02d}  {e['name']}\n      {e['caption']}")
            if not e["caption"]:
                lines.append("      NO CAPTION — add one; CAPTIONS.md will flag it.")
        return "\n".join(lines)


class DirectorySaver:
    """`FigureSaver` for an explicit folder outside the study layout (e.g. an installed wheel).

    Writes the same `<NN>_<name>.pdf` files and `_figures.json` captions. It never clears the
    folder. A rerun may replace only unchanged, previously generated files of the same name.
    """

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        if self.folder.is_symlink():
            raise ValueError(f"Linked figure output folder is not allowed: {self.folder}")
        self.folder.mkdir(parents=True, exist_ok=True)
        self.previous = _owned(self.folder)
        self.entries: list[dict] = []

    def __call__(self, fig: plt.Figure, name: str, caption: str = "", **kwargs) -> Path:
        return self.save(fig, name, caption=caption, **kwargs)

    def save(self, fig: plt.Figure, name: str, *, caption: str = "") -> Path:
        if not caption.strip():
            raise ValueError("Every figure requires a descriptive caption.")
        index = len(self.entries) + 1
        stem = f"{index:02d}_{_slug(name)}"
        path = self.folder / f"{stem}.pdf"
        _guard(path, self.folder)
        _save_pdf(fig, path, self.previous.get(path))
        self.entries.append(
            {"index": index, "stem": stem, "name": name, "caption": caption.strip(), "sha256": file_sha256(path)}
        )
        atomic_text(self.folder / MANIFEST, json.dumps(self.entries, indent=2))
        return path


def _slug(name: str) -> str:
    """A filename-safe version of a figure name. Keeps it readable, not opaque."""
    keep = [c if (c.isalnum() or c in "-_") else "_" for c in name.strip().lower()]
    return "".join(keep).strip("_") or "figure"


def _safe_folder(notebook: str) -> Path:
    """Refuse linked output/figure/phase/notebook folders before clearing or writing."""
    folder = figures_dir(notebook)
    root = notebook_outputs_dir()
    if not folder.is_relative_to(root):
        raise ValueError("Figure folder must remain inside notebook output")
    for part in (folder, *folder.parents):
        if part.is_symlink() or getattr(part, "is_junction", lambda: False)():
            raise ValueError(f"Linked figure output folder is not allowed: {part}")
        if part == root:
            break
    return folder


def _guard(path: Path, folder: Path) -> None:
    """Refuse to write outside this notebook's own folder — a `..` in a figure name would put a
    generated file outside `output/`, the one rule the layout rests on."""
    if folder.resolve() != path.resolve().parent:
        raise ValueError(
            f"figure would be written to {path.resolve()}, outside {folder.resolve()}. "
            f"Figure names are plain names, not paths."
        )
