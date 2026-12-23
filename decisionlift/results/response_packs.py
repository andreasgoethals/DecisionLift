"""Immutable, per-model archives of the exact four files in each released block.

The release index remains authoritative. Nothing here opens the raw response
databases. Publish to a disjoint staging root, then verify it independently.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from decisionlift.core.utils.files import atomic_replace
from decisionlift.core.utils.locking import file_lock
from decisionlift.results import artifacts, store

FILES = ("MANIFEST.json", "features.parquet", "identity.json", "requests.parquet")


def _archive(root: Path, component: str) -> Path:
    artifacts._part(component, "component")
    return artifacts.relative_member(root, component + ".zip")


def require_no_archive(root, component):
    """A pack can arrive ahead of its index. Never shadow it during export."""
    if _archive(root, component).exists():
        raise ValueError(f"{component}: a response archive already exists for this new component")


def _key(row):
    component = row["component"]
    dataset = row["dataset"]
    view = row["representation"]
    artifacts._part(component, "component")
    artifacts._part(dataset, "dataset")
    if view not in {"joint", "per_column"}:
        raise ValueError("Invalid feature representation")
    key = f"{component}/{dataset}/{view}__{row['artifact_id'][:16]}"
    if row["folder"] != key:
        raise ValueError("Invalid feature block identity")
    return key


def packed(root, row):
    """Refuse a second copy even when the expanded copy is incomplete."""
    archive = _archive(root, row["component"])
    if not archive.exists():
        return False
    if not archive.is_file() or artifacts.relative_member(root, _key(row)).exists():
        raise ValueError("Ambiguous packed and expanded feature blocks")
    return True


def _rows(doc, component):
    return [r for r in doc["artifacts"] if r["component"] == component]


def _members(doc, component):
    names = [_key(r) + "/" + f for r in _rows(doc, component) for f in FILES]
    if not names or len(set(names)) != len(names):
        raise ValueError("Missing or repeated block in the release index")
    return set(names)


def block_files(root, row, doc, names=FILES):
    """Stream each member while its archive is open. Consumers must read it before advancing."""
    prefix = _key(row)
    if set(names) != set(FILES) or len(names) != len(FILES):
        raise ValueError("Invalid feature file inventory")
    if not packed(root, row):
        folder = artifacts.relative_member(root, prefix)
        for name in names:
            path = artifacts.relative_member(folder, name)
            with path.open("rb") as stream:
                yield name, path.stat().st_size, stream
        return
    component = row["component"]
    expected = _members(doc, component)
    try:
        with ZipFile(_archive(root, component)) as archive:
            infos = archive.infolist()
            if (
                len(infos) != len(expected)
                or {i.filename for i in infos} != expected
                or any(i.compress_type != ZIP_STORED or i.flag_bits & 1 for i in infos)
            ):
                raise ValueError("Invalid feature archive inventory")
            for name in names:
                info = archive.getinfo(prefix + "/" + name)
                with archive.open(info) as stream:
                    yield name, info.file_size, stream
    except BadZipFile as exc:
        raise ValueError("Corrupt feature archive") from exc


@contextmanager
def source(root, row, doc):
    """Materialise one block for consumers that require physical paths."""
    if not packed(root, row):
        yield Path(root)
        return
    with tempfile.TemporaryDirectory(prefix="decisionlift-block-") as temp:
        folder = artifacts.relative_member(Path(temp), _key(row))
        folder.mkdir(parents=True)
        for name, _, stream in block_files(root, row, doc):
            with (folder / name).open("xb") as dst:
                shutil.copyfileobj(stream, dst, 1 << 20)
        yield Path(temp)


def contains_identical(root, relative, incoming):
    """Single-block fetches can retry against a full pack, never shadow or replace it."""
    if len(relative.parts) != 4:
        return False
    model = relative.parts[0]
    archive = _archive(root, model)
    if not archive.exists():
        return False
    if artifacts.relative_member(root, relative.parent.as_posix()).exists():
        raise ValueError("Both expanded and packed feature blocks exist")
    key = relative.as_posix()
    try:
        with ZipFile(archive) as source:
            found = [i for i in source.infolist() if i.filename == key]
            # A different size already proves different content. Equal sizes still need hashes.
            if len(found) == 1 and found[0].file_size == Path(incoming).stat().st_size:
                with source.open(found[0]) as data:
                    if _sha(data) == artifacts.sha256_file(incoming):
                        return True
    except BadZipFile as exc:
        raise ValueError("Corrupt feature archive") from exc
    raise ValueError(
        "A different feature release occupies this model pack. Use a fresh release root."
    )


def _in_release(staged):
    """Whether the target is `<root>/<suite>/artifacts/responses` rather than plain staging."""
    return staged.name == "responses" and staged.parent.name == "artifacts"


def _staging_lock(staged, suite, component):
    if _in_release(staged):
        if staged.parent.parent.name != suite:
            raise ValueError("Staging suite differs from the release index")
        return store.lock_path(staged.parents[2], f"response-index-{suite}")
    return staged.parent / ".locks" / f"features-{component}.lock"


def _reject_expanded(staged, component):
    folder = artifacts.relative_member(staged, component)
    if folder.exists() and (not folder.is_dir() or any(not p.is_dir() or any(p.iterdir()) for p in folder.iterdir())):
        raise ValueError("Expanded feature directory already present. Use a fresh staging root.")


def _reject_other_release(staged, doc, component):
    """Never add a pack that the index already installed in this root would reject.

    An installed index without this component is fine: packs may precede their index.
    """
    from decisionlift.results import response_release as release

    if not _in_release(staged):
        return
    path = artifacts.relative_member(staged.parents[2], doc["suite"] + "/response-index.json")
    if not path.exists():
        return
    installed = release._index(path)
    present, incoming = (
        sorted(_rows(d, component), key=lambda r: r["folder"]) for d in (installed, doc)
    )
    old, new = (d.get("dataset_sha256") or {} for d in (installed, doc))
    if (
        installed.get("suite") != doc["suite"]
        or installed.get("suite_version") != doc.get("suite_version")
        or (present and present != incoming)
        or any(old[name] != new[name] for name in old.keys() & new.keys())
    ):
        raise ValueError("Installed release index differs. Use a fresh release root.")


def _check_source(pack, directory, doc, component, message):
    """Compare the current source with a pack that has just passed release verification.

    Verification bound the packed Parquet bytes to the index, so hash the source
    against those same digests instead of reading the large members again. The
    index does not pin the exact JSON bytes, so compare those with the pack itself.
    """
    with ZipFile(pack) as archive:
        for row in _rows(doc, component):
            for name in FILES:
                key = _key(row) + "/" + name
                if name.endswith(".parquet"):
                    expected = row[name.removesuffix(".parquet") + "_sha256"]
                else:
                    with archive.open(key) as stream:
                        expected = _sha(stream)
                if artifacts.sha256_file(artifacts.relative_member(directory, key)) != expected:
                    raise ValueError(message)


def publish(index, directory, staged, component):
    """Publish one verified provider. Refuse collisions, permit exact resumption."""
    from decisionlift.results import response_release as release

    directory = Path(directory)
    staged = Path(staged)
    if any(p.is_symlink() or p.is_junction() for p in (directory, staged)) or any(
        a.resolve().is_relative_to(b.resolve())
        for a, b in ((directory, staged), (staged, directory))
    ):
        raise ValueError("Use separate, unlinked response and staging roots")
    doc = release._index(index)
    expected = _members(doc, component)
    staged.mkdir(parents=True, exist_ok=True)
    target = _archive(staged, component)
    with file_lock(_staging_lock(staged, doc["suite"], component)):
        # Cheap refusals come before any bulk hashing or copying.
        _reject_other_release(staged, doc, component)
        _reject_expanded(staged, component)
        release.verify_response_release(index, directory, components=[component])
        if target.exists():
            release.verify_response_release(index, staged, components=[component])
            _check_source(target, directory, doc, component, "Existing pack differs from its source")
            if release._index(index) != doc:
                raise ValueError("Release changed during packing")
            return target
        # The temporary and final names share a volume. Readers can never
        # observe a half-built ZIP. Leave failed staging for diagnosis.
        temp = Path(tempfile.mkdtemp(prefix=".pack-", dir=staged))
        work = temp / target.name
        with ZipFile(work, "x") as archive:
            for key in sorted(expected):
                path = artifacts.relative_member(directory, key)
                info = ZipInfo(key)
                info.file_size = path.stat().st_size
                with path.open("rb") as src, archive.open(info, "w") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
        release.verify_response_release(index, temp, components=[component])
        _check_source(work, directory, doc, component, "Source changed during packing")
        if release._index(index) != doc or target.exists():
            raise ValueError("Release changed during packing")
        _reject_other_release(staged, doc, component)
        _reject_expanded(staged, component)
        atomic_replace(work, target)
        temp.rmdir()
    return target


def install_new(index, directory, destination, components, *, publish_index=None):
    """Install verified packs under the caller's release lock. Commit the index last."""
    from decisionlift.core.utils.files import (
        ReplacementBlocked,
        atomic_replace,
        atomic_text,
        staging_directory,
    )

    destination.mkdir(parents=True, exist_ok=True)
    with staging_directory(destination) as stage:
        # Keep pack locks outside the permanent release and avoid a nested index lock.
        archives = [publish(index, directory, stage / "ready", c) for c in sorted(components)]
        installed = []
        try:
            for path in archives:
                target = _archive(destination, path.stem)
                _reject_expanded(destination, path.stem)
                if target.exists():
                    raise FileExistsError(target)
                atomic_replace(path, target)
                installed.append((path, target))
            if publish_index is not None:
                atomic_text(publish_index, index.read_text(encoding="utf-8"))
        except BaseException:
            blocked = []
            for path, target in reversed(installed):
                try:
                    atomic_replace(target, path)
                except OSError as exc:
                    blocked.append((target.name, exc))
            if blocked:
                names = ", ".join(name for name, _ in blocked)
                raise ReplacementBlocked(f"Cannot restore {names}. Check recovered files in {stage}") from blocked[0][1]
            raise


def _sha(stream):
    import hashlib

    return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("staged", type=Path)
    parser.add_argument("component")
    path = publish(**vars(parser.parse_args()))
    print(path.name, artifacts.sha256_file(path))


if __name__ == "__main__":
    main()
