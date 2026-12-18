"""The compact Dataset has a small public directory tree and stable local filenames.

Translate only the finite inventory of release files. Prepared tables and per-view
archives already have stable paths. Old compact releases remain readable by commit.
"""
from __future__ import annotations

from pathlib import Path

from decisionlift.results import artifacts, compact

# The registry is also the allowlist for migrating a previous flat release.
PATHS = {
    name: ("metadata/" + name if name.endswith(".json") else
           "results/" + name if name == compact.MEASUREMENTS else
           f"results/{Path(name).suffix[1:]}/{name}")
    for name in (*compact.TABLE_FILES, compact.MEASUREMENTS, "response-index.json", "release.json", "resources.json")
}


def patterns(names):
    """Select only requested members of either format in a single pinned download."""
    return list(dict.fromkeys([*names, *(PATHS[name] for name in names if name in PATHS)]))


def organised(root):
    """No fallback between revisions when a download or a release contains both layouts."""
    nested = any((root / key).exists() for key in PATHS.values())
    if nested and (any((root / name).exists() for name in PATHS)
                   or not (root / PATHS["release.json"]).is_file()):
        raise ValueError("Mixed or incomplete compact Dataset layout")
    return nested


def arrange(root):
    """Move the verified compact stage into its final directories before publication."""
    if organised(root) or not (root / "release.json").is_file():
        raise ValueError("Expected a complete flat staging directory")
    for name, key in PATHS.items():
        src = artifacts.relative_member(root, name)
        if src.is_file():
            dst = artifacts.relative_member(root, key)
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)


def unpack_download(root):
    """Apply the existing byte-for-byte checks to a temporary selective download."""
    if organised(root):
        for name, key in PATHS.items():
            src = artifacts.relative_member(root, key)
            if src.is_file():
                src.rename(root / name)


def superseded(previous, proposed):
    """Retire only known flat aliases with a replacement in the same commit."""
    extras = set(previous) - set(proposed) - {".gitattributes"}
    if extras and (not {"release.json", "MANIFEST.json", compact.MEASUREMENTS} <= extras
                   or any(name not in PATHS or PATHS[name] not in proposed for name in extras)
                   or any(key in previous for key in PATHS.values())):
        raise ValueError("Refusing to mix releases or leave older files in the Dataset")
    return sorted(extras)
