"""Run identities from declared config versions, plus the execution environment.

Each experiment or stage declares an integer ``version:`` in its config file (a section may
declare its own; otherwise it inherits the file's). Records, receipts and exports store
``run_identity(...)``: those versions plus the git commit and a dirty flag. Resume and
verification compare versions only, so moving or copying a module never changes an
identity; a scientific code change is recorded by bumping the version. The commit is
provenance, and ``changed_since`` reports (never blocks) source changes since the commits
that produced an export's inputs. Content checksums remain for data integrity and for
frozen third-party code (``frozen_sources``).
"""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import tomllib
from pathlib import Path

import yaml

from decisionlift.core.utils import paths


def execution_runtime() -> dict:
    """Fingerprint the effective image and installed environment used for a measurement."""
    from decisionlift.core.platform import active_identity
    from decisionlift.core.utils.serialization import digest

    image = active_identity() or {}
    if not image and os.environ.get("DECISIONLIFT_CONTROL_IMAGE"):
        from decisionlift.core.platform import control_runtime_marker

        image = json.loads(
            (Path(os.environ["DECISIONLIFT_CONTROL_IMAGE"]) / control_runtime_marker()).read_text(encoding="utf-8")
        )
    packages = {
        d.metadata["Name"].lower().replace("_", "-"): d.version
        for d in importlib.metadata.distributions()
    }
    return {
        "python": platform.python_version(),
        "platform": platform.system(),
        "container_id": image.get("container_id"),
        "packages_sha256": digest(packages),
    }


#: Extras that install only framework-catalogue components (status "unqualified"). No study
#: component names one, so they stay outside the release environment identity: registering a
#: catalogue component never changes `evaluation_identity`.
CATALOGUE_EXTRA_PREFIX = "catalogue-"


def runtime_requirements(project_file):
    """One runtime namespace for published extras and pinned checkout-only groups."""
    extras = project_file.get("project", {}).get("optional-dependencies", {})
    groups = project_file.get("dependency-groups", {})
    if extras.keys() & groups.keys():
        raise ValueError("A runtime cannot be both an extra and a dependency group")
    return {**extras, **groups}


def environment_identity(file) -> str:
    """Identify runtime pins, preserving the existing B0 contract across packaging-only edits."""
    from decisionlift.core.utils.serialization import digest

    with file.open("rb") as stream:
        config = tomllib.load(stream)
    project = config["project"]
    projection = {key: project.get(key) for key in ("requires-python", "dependencies", "optional-dependencies")}
    if isinstance(projection["optional-dependencies"], dict):
        projection["optional-dependencies"] = {
            name: value for name, value in runtime_requirements(config).items()
            if not name.startswith(CATALOGUE_EXTRA_PREFIX)}
    projection["build-system"] = config.get("build-system")
    signature = digest(projection)
    # Runtime/build declarations of the qualified 4a4ec94 checkout, and its original file ID.
    if signature == "c7ea9cf80e650ac3a9a8d31726e2fd6b69b2a93ff76ce858dc854d3854301db2":
        return "6c95f1f94fe0ff8c5b6d1b45b548600b5e37e88c99f640e4981511fc977dcc7c"
    return digest({"format": "runtime-requirements-v1", "requirements": projection})


#: Default paths whose changes `changed_since` reports.
SOURCE_PATHS = ("decisionlift", "deployments", "study", "src", "scripts", "config")


def source_hash(path):
    """Treat CRLF/LF as equal in text source; shell scripts must actually use LF."""
    content = path.read_bytes()
    if path.suffix in {".sh", ".slurm"} and b"\r" in content:
        raise ValueError(f"Shell source must use LF line endings: {path.name}")
    return hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()


def _declared(mapping):
    value = mapping.get("version") if isinstance(mapping, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 1 else None


def config_version(name: str) -> int:
    """The integer ``version:`` declared by a config file or section (`B1/protocol`).

    Read from the file itself, not through ``extends:``: a version belongs to the
    configuration that declares it. A section without its own version uses the file's.
    """
    path = paths.config_path(name)
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    section = paths.config_section(name)
    own = _declared(((raw or {}).get("sections") or {}).get(section)) if section else None
    version = own or _declared(raw)
    if version is None:
        raise ValueError(f"Config {name} declares no integer version")
    return version


def versions(*names: str) -> dict[str, int]:
    """``{config name: declared version}`` for the named experiments or stages."""
    return {name: config_version(name) for name in dict.fromkeys(names)}


def version_label(*names: str) -> str:
    """A compact hashable form of `versions` (``"A2=1"``) for design fields and columns."""
    return ",".join(f"{name}={version}" for name, version in versions(*names).items())


def _git(*args):
    # Git only reads provenance. Do not pass an inference process's credentials to it.
    keep = {"PATH", "SYSTEMROOT", "WINDIR", "PATHEXT", "COMSPEC", "TEMP", "TMP", "TMPDIR",
            "HOME", "USERPROFILE", "LANG", "LC_ALL", "GIT_INDEX_FILE", "GIT_DIR", "GIT_WORK_TREE"}
    env = {k: v for k, v in os.environ.items() if k.upper() in keep}
    try:
        result = subprocess.run(["git", *args], cwd=paths.REPO_ROOT, text=True, env=env,
                                capture_output=True, check=False, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


@functools.lru_cache(maxsize=1)
def git_state() -> tuple[str | None, bool | None]:
    """``(commit, dirty)`` of this checkout, or ``(None, None)`` without git (containers)."""
    commit = _git("rev-parse", "HEAD")
    if not commit:
        return None, None
    status = _git("status", "--porcelain")
    return commit, None if status is None else bool(status)


def run_identity(*names: str) -> dict:
    """``{"versions": {...}, "commit": ..., "dirty": bool}`` stored with each result.

    Only ``versions`` take part in resume and verification; commit and dirty are provenance.
    """
    commit, dirty = git_state()
    return {"versions": versions(*names), "commit": commit, "dirty": dirty}


def changed_since(commits, paths_=SOURCE_PATHS):
    """Files under `paths_` changed since any of `commits` (``git diff --name-only``).

    A non-blocking warning field for export manifests: returns the sorted file list (empty
    when nothing changed), or ``"unavailable"`` when git or a recorded commit is missing.
    """
    commits = sorted({c for c in commits} if commits is not None else set(), key=str)
    if not commits or any(not isinstance(c, str) or not c for c in commits):
        return "unavailable"
    changed = set()
    for commit in commits:
        listed = _git("diff", "--name-only", commit, "--", *paths_)
        if listed is None:
            return "unavailable"
        changed.update(line for line in listed.splitlines() if line)
    return sorted(changed)


#: Frozen third-party trees: declared identity name -> current location. The names are the
#: trees' locations until 3 December 2026; keeping them as names makes the checksums (part of
#: the B0 evaluation identity) independent of where the trees live.
FROZEN_TREES = {
    "src/evaluation/vendor": "decisionlift/models/encoders/vendor",
    "src/data/upstream": "decisionlift/datasets/upstream",
}


def frozen_sources() -> dict[str, str]:
    """Content checksums of frozen third-party code (vendored TAR, data-source snapshots)."""
    root = paths.structure.PACKAGE_ROOT.parent if paths.structure.INSTALLED else paths.REPO_ROOT
    found = {}
    for name, location in FROZEN_TREES.items():
        tree = root / location
        if not tree.is_dir():
            raise FileNotFoundError(f"Missing packaged reference sources: {location}")
        files = [*tree.rglob("*.py"), *([tree / "SOURCE.json"] if name.endswith("vendor") else [])]
        for p in sorted(files):
            if p.is_file():
                found[f"{name}/{p.relative_to(tree).as_posix()}"] = source_hash(p)
    return dict(sorted(found.items()))


def environment() -> dict:
    versions_ = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "PyYAML", "matplotlib", "pyarrow"):
        versions_[package] = importlib.metadata.version(package)
    return versions_


def declared_versions() -> dict[str, int]:
    """Every registered config file's declared version (notebook execution identity)."""
    from decisionlift.core.utils import structure

    found = {}
    for entry in structure.registry().entries:
        if getattr(entry, "config", False):
            try:
                found[entry.id] = config_version(entry.id)
            except (OSError, ValueError):
                continue
    return found


def provenance() -> dict:
    commit, dirty = git_state()
    submodules = _git("submodule", "status")
    return {
        "versions": declared_versions(),
        "git_head": commit,
        "git_dirty": dirty,
        "tfm_library_pin": _git("rev-parse", "--verify", "HEAD:tfm-library"),
        "submodule_status": submodules.splitlines() if submodules is not None else None,
        "environment": environment(),
    }
