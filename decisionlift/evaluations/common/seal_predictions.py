"""Stage a smaller idle evaluation and prove its equivalence, without changing the source.

Both paths must be the results/ directory for one phase. The caller must fence
readers and writers before cutover. This command never publishes or deletes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from decisionlift.core.utils.serialization import canonical_json
from decisionlift.evaluations.common import predictions
from decisionlift.results import artifacts
from decisionlift.results import packed_predictions as packs
from decisionlift.results import prediction_codec as codec
from decisionlift.results import prediction_index as index

_TABLES = ("metadata", "records", "folds", "field_attribution")


def stamp(path):
    if (path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1
            or any(Path(str(path) + s).exists() for s in ("-wal", "-journal", "-shm"))):
        raise ValueError(f"Store is not idle or is shared: {path}")
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _check(db, tables):
    schema = db.execute("SELECT type,name,sql FROM sqlite_schema").fetchall()
    if ({name for kind, name, _ in schema if kind == "table"} != set(tables)
            or any(k != "table" and (k != "index" or sql) for k, _, sql in schema)):
        raise ValueError("Unexpected SQLite schema")
    if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
        raise ValueError("Corrupt prediction store")


def _digest(h, row):
    h.update(canonical_json(row).encode() + b"\n")


def _private(source, dataset, dest=None, *, expand=False):
    """Stream in insertion order. Include all records, even attempted or orphan folds."""
    with index._read(source) as db:
        db.execute("PRAGMA cache_size=-98304")
        extra = ("parquet_prefixes",) if predictions._has_table(db, "parquet_prefixes") else ()
        _check(db, (*_TABLES, *extra))
        if db.execute("SELECT value FROM metadata WHERE key='schema'").fetchone() != (predictions.SCHEMA,):
            raise ValueError("Unknown evaluation schema")
        h = hashlib.sha256()
        counts = {}
        for table in _TABLES:
            n = 0
            _digest(h, table)
            for row in db.execute(f"SELECT * FROM {table} ORDER BY rowid"):
                if table == "records":
                    key, text, blob = row
                    body = json.loads(text)
                    if body["metadata"]["dataset_id"] != dataset:
                        raise ValueError("Evaluation dataset differs")
                    raw = codec.checked(db, body, blob)
                    _digest(h, (key, text, body["predictions"]["sha256"]))
                    if dest is not None:
                        if expand:
                            dest.execute("INSERT INTO records VALUES (?,?,?)", (key, text, raw))
                        else:
                            predictions._insert(dest, (key, text, raw))
                else:
                    _digest(h, row)
                    if dest is not None:
                        slots = ",".join("?" for _ in row)
                        dest.execute(f"INSERT INTO {table} VALUES ({slots})", row)
                n += 1
            counts[table] = n
        return {"sha256": h.hexdigest(), "tables": counts}


def _members(path):
    if path.name == packs.NAME:
        with index._read(path) as public:
            _check(public, ("folds",))
            yield from public.execute("SELECT member,sha256,parquet FROM folds ORDER BY rowid")
        return
    if artifacts.verify_manifest(path.parent):
        raise ValueError(f"Bad prediction manifest: {path}")
    raw = path.read_bytes()
    files = json.loads(raw)["files"]
    # Export rebuilds these manifests. Prove the original is reproducible too.
    canonical = {"schema": artifacts.MANIFEST_SCHEMA, "files": {}}
    for name in sorted(files):
        member = (path.parent / name).relative_to(path.parents[2]).as_posix()
        packs._member(member)
        if Path(name).name != name or not name.endswith(".parquet"):
            raise ValueError(f"Unexpected loose file: {name}")
        data = (path.parent / name).read_bytes()
        sha = files[name]["sha256"]
        canonical["files"][name] = {"sha256": sha, "bytes": len(data)}
        yield member, sha, data
    if not files or raw != (json.dumps(canonical, indent=1) + "\n").encode():
        raise ValueError(f"Cannot reproduce original prediction manifest: {path}")


def _exports(source, phase, dataset, cells, dest, existing=None):
    """Check original hash before writing references. Unmatched publications survive in full."""
    h = hashlib.sha256()
    total = shared = 0
    if existing is not None:
        # Keep the original member order and exact reference bytes. verify() below
        # resolves and hashes every reference against the newly staged private DB.
        with index._read(existing) as old:
            _check(old, ("exports",))
            for component, member, checksum, key, content in old.execute(
                "SELECT component,member,sha256,record_id,content FROM exports ORDER BY rowid"
            ):
                index._part(component)
                packs._member(member)
                dest.execute("INSERT INTO exports VALUES (?,?,?,?,?)", (component, member, checksum, key, content))
                _digest(h, (component, member, checksum))
                total += 1
                shared += key is not None
    with index._read(source) as db:
        db.execute("PRAGMA cache_size=-262144")
        for path in cells:
            component = index._part(path.parents[1 if path.name == packs.NAME else 3].name)
            for member, checksum, data in _members(path):
                packs._member(member)
                if hashlib.sha256(data).hexdigest() != checksum:
                    raise ValueError(f"Corrupt published member: {member}")
                key, stored = index.encode(db, data, dataset=dataset, component=component, phase=phase)
                try:
                    dest.execute("INSERT INTO exports VALUES (?,?,?,?,?)",
                                 (component, member, checksum, key, stored))
                except sqlite3.IntegrityError as exc:
                    raise ValueError(f"Duplicate prediction member: {component}/{member}") from exc
                _digest(h, (component, member, checksum))
                total += 1
                shared += key is not None
    return {"sha256": h.hexdigest(), "members": total, "projected": shared}


def verify(private, archive):
    """Reopen only the smaller pair. Read and checksum every original Parquet stream."""
    result = {"private": _private(private, private.stem)}
    if archive is not None:
        h = hashlib.sha256()
        total = shared = 0
        with index._read(private) as source, index._read(archive) as dest:
            source.execute("PRAGMA cache_size=-262144")
            _check(dest, ("exports",))
            for component, member, *row in dest.execute("SELECT * FROM exports ORDER BY rowid"):
                _, checksum = index.decode(source, row)
                _digest(h, (component, member, checksum))
                total += 1
                shared += row[1] is not None
        result["exports"] = {"sha256": h.hexdigest(), "members": total, "projected": shared}
    return result


def _fresh(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o600, exist_ok=False)
    db = sqlite3.connect(path)
    db.execute("PRAGMA cache_size=-131072")
    return closing(db)


def _roots(root, target, phase, dataset):
    phase, dataset = index._part(phase), index._part(dataset)
    root, target = Path(root).resolve(), Path(target).resolve()
    if root.is_relative_to(target) or target.is_relative_to(root):
        raise ValueError("Use separate source and staging roots")
    return root, target, phase, dataset


def _copy_private(source, candidate, dataset, *, expand=False):
    with _fresh(candidate) as db, db:
        predictions._initialize(db)
        db.execute("BEGIN")
        # Replace the new schema marker with the original metadata in insertion order.
        db.execute("DELETE FROM metadata")
        return _private(source, dataset, db, expand=expand)


def expand(root, target, phase, dataset, *, private_only=False):
    """Rebuild a self-contained, legacy-readable copy of the sealed snapshot.

    Only the snapshot is restored. Refuse later additions so callers cannot
    mistake a partial copy for the entire current study.
    """
    root, target, phase, dataset = _roots(root, target, phase, dataset)
    rel = Path("evaluation") / (dataset + ".sqlite3")
    folder = Path("predictions") / phase
    source = index.dataset_index(root / folder, dataset)
    if any((root / folder).glob(f"*/{dataset}/**/*.parquet")) or any(
        (root / folder).glob(f"*/{dataset}/{packs.NAME}")
    ):
        raise ValueError("Additional live exports exist alongside the snapshot")
    # An absent index could also indicate damage to a paired snapshot.
    # Require explicit confirmation that the original stage had no exports.
    if private_only and (source.exists() or source.is_symlink()):
        raise ValueError("A private-only recovery cannot omit the export index")
    stores = (root / rel,) if private_only else (source, root / rel)
    stamps = {p: stamp(p) for p in stores}
    before = _copy_private(root / rel, target / rel, dataset, expand=True)
    if _private(target / rel, dataset) != before:
        raise ValueError("Restored evaluation differs")
    if private_only:
        if _inventory(root, rel, folder, source.relative_to(root), dataset)[2] != {rel.as_posix(): stamps[root / rel]}:
            raise ValueError("Prediction stores changed during recovery")
        return {"private": before, "members": 0}
    count = 0
    with index._read(source) as archive, index._read(target / rel) as db:
        _check(archive, ("exports",))
        for component, in archive.execute("SELECT DISTINCT component FROM exports"):
            cell = target / folder / index._part(component) / dataset
            with _fresh(cell / packs.NAME) as dest, dest:
                dest.execute(packs.TABLE)
                for member, *row in archive.execute(
                    "SELECT member,sha256,record_id,content FROM exports WHERE component=? ORDER BY rowid",
                    (component,),
                ):
                    data, checksum = index.decode(db, row)
                    dest.execute("INSERT INTO folds VALUES (?,?,?)", (packs._member(member), checksum, data))
                    count += 1
            with index._read(cell / packs.NAME) as restored:
                _check(restored, ("folds",))
                for member, checksum, data in restored.execute("SELECT * FROM folds"):
                    if hashlib.sha256(data).hexdigest() != checksum:
                        raise ValueError(f"Restored prediction differs: {member}")
    if any(stamp(p) != st for p, st in stamps.items()):
        raise ValueError("Prediction stores changed during recovery")
    return {"private": before, "members": count}


def _inventory(root, rel, directory, link, dataset):
    existing = root / link
    if not existing.exists() and not existing.is_symlink():
        existing = None
    cells = sorted((root / directory).glob(f"*/{dataset}/{packs.NAME}"))
    loose = sorted((root / directory).glob(f"*/{dataset}/**/*.parquet"))
    manifests = sorted((root / directory).glob(f"*/{dataset}/*/*/{artifacts.MANIFEST}"))
    if {p.parent for p in loose} != {p.parent for p in manifests}:
        raise ValueError("Unmanifested or misplaced loose prediction files")
    cells.extend(manifests)
    files = [root / rel, *cells, *loose]
    if existing is not None:
        files.append(existing)
    if any(f.resolve() != f for f in files):
        raise ValueError("Linked prediction paths are not supported")
    return cells, existing, {f.relative_to(root).as_posix(): stamp(f) for f in files}


def stage(root, target, phase, dataset):
    """Seal an idle study, including any new exports beside a previous index."""
    root, target, phase, dataset = _roots(root, target, phase, dataset)
    rel = Path("evaluation") / (dataset + ".sqlite3")
    directory = Path("predictions") / phase
    link = index.dataset_index(directory, dataset)
    original, candidate = root / rel, target / rel
    cells, existing, old = _inventory(root, rel, directory, link, dataset)
    evidence = {"private": _copy_private(original, candidate, dataset)}
    archive = target / link if cells or existing else None
    if archive:
        with _fresh(archive) as db, db:
            db.execute(index.TABLE)
            evidence["exports"] = _exports(original, phase, dataset, cells, db, existing)
    new = {f.relative_to(target).as_posix(): stamp(f) for f in (candidate, archive) if f}
    if evidence != verify(candidate, archive):
        raise ValueError("Staged predictions differ from source")
    for folder, stamps in ((root, old), (target, new)):
        if _inventory(folder, rel, directory, link, dataset)[2] != stamps:
            raise ValueError("Prediction stores changed during verification")
    return dict(phase=phase, dataset=dataset, source=old, candidate=new, evidence=evidence,
                before=sum(s[2] for s in old.values()), after=sum(s[2] for s in new.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("phase")
    parser.add_argument("dataset")
    parser.add_argument("--expand", action="store_true", help="Restore a sealed pair to independent stores")
    parser.add_argument("--private-only", action="store_true", help="Expand a snapshot staged without exports")
    options = vars(parser.parse_args())
    if not options["expand"] and options.pop("private_only"):
        parser.error("--private-only requires --expand")
    action = expand if options.pop("expand") else stage
    print(json.dumps(action(**options), sort_keys=True))


if __name__ == "__main__":
    main()
