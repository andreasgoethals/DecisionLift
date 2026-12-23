"""External workspace ownership for local development. Study assets use decisionlift."""

import os
import stat
import time
from pathlib import Path

WORK_NAME = "DecisionLift"
REPO_ROOT = Path(__file__).resolve().parents[2]


def on_vsc():
    return bool(os.environ.get("VSC_DATA") or os.environ.get("SLURM_JOB_ID"))


def _relative_parts(name: str) -> tuple[str, ...]:
    parts = tuple(name.split("/"))
    if (
        any(p in {"", ".", ".."} or p.endswith((" ", ".")) for p in parts)
        or "\\" in name
        or ":" in name
    ):
        raise ValueError("Use a relative identifier with / separators and no traversal.")
    return parts


def _contained(root: Path, *parts: str) -> Path:
    for part in parts:
        _relative_parts(part)
    folder = root.joinpath(*parts)
    if folder.resolve() != root.resolve().joinpath(*parts):
        raise ValueError("Path escapes its location through a link.")
    return folder


def reject_links(path: Path) -> None:
    for item in (path, *path.parents):
        if os.path.lexists(item) and (
            item.is_symlink()
            or getattr(item.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(f"Refusing linked path: {item}")


def checked_child(root: Path, *parts: str) -> Path:
    child = _contained(root, *parts)
    reject_links(child)
    return child


def work_dir(*, claim: bool = False) -> Path:
    """A local checkout owns one disjoint tree. Share the project-uv marker protocol."""
    if on_vsc():
        raise ValueError("Use VSC scratch and the PROJECT SIF on VSC.")
    name = WORK_NAME
    root = Path(
        os.environ.get("PROJECT_WORK_DIR", Path.home() / "Project Work" / name)
    ).expanduser()
    if (
        not root.is_absolute()
        or ".." in root.parts
        or root.is_relative_to(REPO_ROOT)
        or REPO_ROOT.is_relative_to(root)
        or root == Path.home() / "Project Work"
        or any(p.casefold() == "_shared" for p in root.parts)
    ):
        raise ValueError("Choose an absolute, separate project work directory.")
    marker = checked_child(root, ".project-root")
    if any(
        (p / ".git").exists()
        or (
            (p / ".project-root").exists()
            and Path((p / ".project-root").read_text("utf-8").strip()) != REPO_ROOT
        )
        for p in root.parents
    ):
        raise ValueError("Do not nest work inside another project.")
    # Check the marker after listing in case a simultaneous claim created the first entry.
    if root.exists() and any(root.iterdir()) and not marker.exists():
        raise ValueError("Refusing to claim nonempty unmanaged work directory.")
    if claim and not marker.exists():
        root.mkdir(parents=True, exist_ok=True)
        try:
            with marker.open("x", encoding="utf-8") as handle:
                handle.write(str(REPO_ROOT) + "\n")
        except FileExistsError:
            pass  # Another invocation won the exclusive create. Verify its claim below.
    if marker.exists():
        reject_links(marker)
        # A concurrent first use can briefly see the marker before its writer closes it.
        for _ in range(10):
            owner = marker.read_text("utf-8").strip()
            if owner:
                break
            time.sleep(0.01)
        if not owner or Path(owner) != REPO_ROOT:
            raise ValueError("Work directory belongs to another checkout. Set PROJECT_WORK_DIR.")
    return root


def uv_cache_dir(work: Path) -> Path:
    """One external package cache can serve unrelated, independently locked environments."""
    default = Path.home() / "Project Work" / "_Shared" / "Package Cache" / "uv"
    cache = Path(os.environ.get("UV_CACHE_DIR") or default).expanduser()
    if not cache.is_absolute() or ".." in cache.parts:
        raise ValueError("UV_CACHE_DIR must be an absolute path without traversal.")
    reject_links(cache)
    if any(cache.is_relative_to(p) or p.is_relative_to(cache) for p in (work, REPO_ROOT)):
        raise ValueError("UV_CACHE_DIR must be separate from the checkout and project work.")
    if any(
        (p / ".git").exists() or (p / ".project-root").exists() for p in (cache, *cache.parents)
    ):
        raise ValueError("Keep UV_CACHE_DIR outside repositories and project work folders.")
    return cache
