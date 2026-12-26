"""Compact immutable prediction records and resumable folds, one SQLite file per dataset.

Parquet payloads stay on PROJECT. Transactions are short; fitting never holds a
database transaction. DELETE journalling is deliberate for shared filesystems.
"""

from __future__ import annotations

import io
import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from itertools import chain, groupby, islice
from pathlib import Path

import pandas as pd

from decisionlift.core.utils import paths
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import canonical_json, digest, write_json
from decisionlift.evaluations.common.cache_lock import transaction_lock as _gate
from decisionlift.results import prediction_codec as codec

SCHEMA = "jevpfn.evaluation.v1"


def database(dataset_id, phase):
    return paths.results_dir(
        "evaluation", paths.output_component(dataset_id) + ".sqlite3", phase=phase
    )


@contextmanager
def connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=120)) as db:
        _initialize(db)
        with db:
            yield db


def _initialize(db):
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute("PRAGMA synchronous=FULL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS records (
            id TEXT PRIMARY KEY, body TEXT NOT NULL, predictions BLOB NOT NULL);
        CREATE TABLE IF NOT EXISTS folds (
            id TEXT PRIMARY KEY, recipe TEXT NOT NULL, records TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS field_attribution (
            id TEXT PRIMARY KEY, fold_recipe_id TEXT NOT NULL, body TEXT NOT NULL);
    """)
    db.execute("INSERT OR IGNORE INTO metadata VALUES ('schema', ?)", (SCHEMA,))
    db.commit()
    if db.execute("SELECT value FROM metadata WHERE key='schema'").fetchone() != (SCHEMA,):
        raise ValueError("Unknown evaluation database schema")


@contextmanager
def readonly(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True,
                                 timeout=120, factory=codec.Snapshot)) as db:
        yield db


@dataclass(frozen=True)
class RecordRef:
    database: Path
    key: str

    def __str__(self):
        return f"{self.database}#{self.key}"

    @property
    def name(self):
        return self.key

    def is_relative_to(self, root):
        return self.database.is_relative_to(root)

    def read_text(self, encoding="utf-8"):
        with _gate(self.database), readonly(self.database) as db:
            row = db.execute("SELECT body FROM records WHERE id=?", (self.key,)).fetchone()
        if row is None:
            raise ValueError("Missing evaluation record")
        return row[0]


def read_predictions(record):
    if isinstance(record, RecordRef):
        with _gate(record.database), readonly(record.database) as db:
            row = db.execute("SELECT body, predictions FROM records WHERE id=?", (record.key,)).fetchone()
            if row is None:
                raise ValueError("Missing evaluation record")
            payload = codec.checked(db, json.loads(row[0]), row[1])
        return pd.read_parquet(io.BytesIO(payload))
    body = json.loads(record.read_text(encoding="utf-8"))
    from decisionlift.core.utils.serialization import file_sha256

    path = record.parent / body["predictions"]["file"]
    if (
        path.resolve().parent != record.parent.resolve()
        or file_sha256(path) != body["predictions"]["sha256"]
    ):
        raise ValueError("Corrupt prediction payload")
    return pd.read_parquet(path)


def _insert(db, row):
    key, text, data = row
    outer = json.loads(text)["metadata"].get("prediction_role") == "outer_test"
    _insert_prepared(db, key, text, codec.prepare(data, outer=outer))


def _insert_prepared(db, key, text, prepared):
    db.execute("INSERT INTO records VALUES (?,?,?)", (key, text, codec.store(db, prepared)))


def _logical(db, row):
    if row is None:
        return None
    return row[0], row[1], codec.unpack(db, row[2])


def save(record, payload, run_id, phase):
    path = paths.require_project_output(database(record["metadata"]["dataset_id"], phase))
    record = {**record, "schema_version": 2}
    text = canonical_json(record)
    prepared = codec.prepare(payload, outer=record["metadata"].get("prediction_role") == "outer_test")
    with _gate(path, write=True), connect(path) as db:
        try:
            db.execute("BEGIN IMMEDIATE")
            _insert_prepared(db, run_id, text, prepared)
        except sqlite3.IntegrityError as exc:
            raise FileExistsError("Immutable evaluation record already exists") from exc
    # A stable small locator, not thousands of per-fold metadata files on DATA.
    locator = paths.manifests_dir(phase) / "evaluations" / f"{path.stem}.json"
    expected = {
        "schema": SCHEMA,
        "dataset_id": path.stem,
        "project_relative_path": f"results/evaluation/{path.name}",
        "description": "Predictions, metrics, timings and completion records are in SQLite.",
    }
    # Concurrent local workers may otherwise replace the same open file on Windows.
    with file_lock(locator.with_suffix(".lock")):
        if not locator.is_file() or json.loads(locator.read_text(encoding="utf-8")) != expected:
            write_json(locator, expected)
    return RecordRef(path, run_id)


def complete(recipe, records, phase):
    path = database(recipe["dataset_id"], phase).resolve()
    if any(not isinstance(r, RecordRef) or r.database.resolve() != path for r in records):
        raise ValueError("A fold must use records in its own dataset store")
    refs = [{"id": r.key, "sha256": digest(json.loads(r.read_text()))} for r in records]
    with _gate(path, write=True), connect(path) as db:
        row = (digest(recipe), canonical_json(recipe), canonical_json(refs))
        old = db.execute("SELECT id, recipe, records FROM folds WHERE id=?", (row[0],)).fetchone()
        if old is not None and old != row:
            raise ValueError("Conflicting completed fold")
        db.execute("INSERT OR IGNORE INTO folds VALUES (?, ?, ?)", row)


def allocation_variants(recipe, threads):
    """Enumerate only the CPU caps allowed by the same scientific thread request."""
    declared = {**recipe["estimator_settings"], "threads": threads}
    declared.pop("requested_threads", None)
    for cap in range(1, threads + 1):
        yield {**recipe, "estimator_settings": declared if cap == threads else
               {**declared, "threads": cap, "requested_threads": threads}}


def matches_replay(recipe, expected):
    if digest(recipe) == expected:
        return True
    settings = recipe.get("estimator_settings") or {}
    threads = settings.get("requested_threads", settings.get("threads"))
    return (type(threads) is int and 1 < threads <= 128
            and any(digest(candidate) == expected for candidate in allocation_variants(recipe, threads)))


def resume_recipe(recipe, phase):
    """Match historic CPU caps without rewriting a completed record or its digest.

    The scheduler can only reduce the declared thread count. Look up possible keys
    through the primary index, keeping estimator, split and feature settings exact.
    """
    settings = recipe.get("estimator_settings") or {}
    threads = settings.get("requested_threads", settings.get("threads"))
    if type(threads) is not int or threads <= 1:
        return recipe
    path = database(recipe["dataset_id"], phase)
    legacy = paths.results_dir("cv_folds", phase=phase)
    has_markers = legacy.is_dir()
    if not path.exists() and not has_markers:
        return recipe
    if threads > 128:
        # Keep the query bounded even for an arbitrary user-provided thread count.
        from decisionlift.evaluations.common.cohorts import arm_recipe_id

        key = arm_recipe_id(recipe)
        return next((r for r in all_recipes(phase, dataset_id=recipe["dataset_id"])
                     if r["outer_fold"] == recipe["outer_fold"] and arm_recipe_id(r) == key), recipe)
    candidates = {digest(item): item for item in allocation_variants(recipe, threads)}
    matches = set()
    if path.exists():
        with _gate(path), readonly(path) as db:
            if _has_folds(db):
                params = ",".join("?" for _ in candidates)
                matches.update(row[0] for row in db.execute(
                    f"SELECT id FROM folds WHERE id IN ({params})", tuple(candidates)))
    if has_markers:
        matches.update(k for k in candidates if (legacy / (k + ".json")).is_file())
    if len(matches) > 1:
        raise ValueError(f"Conflicting attempts for {phase} outer fold {recipe['outer_fold']}")
    return candidates[matches.pop()] if matches else recipe


def completed(recipe, phase):
    rows = verified_records(recipe, phase)
    return None if rows is None else [ref for ref, _, _ in rows]


def verified_records(recipe, phase):
    """Return refs, metadata and original bytes for a single verified fold."""
    return next(verified_folds([recipe], phase))[1]


def _snapshot_entries(db, recipe):
    fold_id = digest(recipe)
    row = db.execute("SELECT recipe, records FROM folds WHERE id=?", (fold_id,)).fetchone()
    if row is None:
        return None
    if json.loads(row[0]) != recipe:
        raise ValueError("Fold recipe identity differs")
    entries = []
    for item in json.loads(row[1]):
        stored = db.execute("SELECT body, predictions FROM records WHERE id=?", (item["id"],)).fetchone()
        if stored is None:
            raise ValueError("Missing evaluation record")
        entries.append((item, stored[0], codec.encoded(db, stored[1])))
    return fold_id, entries


def verified_folds(recipes, phase):
    """Read adjacent folds from the same store using short, bounded snapshots.

    Copy compressed members while holding the lease. Verify each checksum after
    closing it. No yielded result retains a transaction or prefix cache.
    """
    for dataset, group in groupby(recipes, key=lambda recipe: recipe["dataset_id"]):
        path = database(dataset, phase)
        if not path.exists():
            for recipe in group:
                yield recipe, None
            continue
        while first := next(group, None):
            pending = []
            size = 0
            with _gate(path), readonly(path) as db:
                db.execute("BEGIN")
                db.verified_prefixes = {}
                ready = _has_folds(db)
                for recipe in chain((first,), islice(group, 31)):
                    entry = _snapshot_entries(db, recipe) if ready else None
                    pending.append((recipe, entry))
                    if entry is not None:
                        size += sum(len(blob) for _, _, (blob, _) in entry[1])
                    if size >= 16 << 20:
                        break
            for recipe, entry in pending:
                yield recipe, None if entry is None else _verify_entries(path, recipe, *entry)


def _verify_entries(path, recipe, fold_id, entries):
    # Shared file locks serialize threads in this process. Decode and hash only
    # after releasing the lock, using bytes from the same SQLite snapshot.
    result, roles = [], []
    for item, text, prepared in entries:
        body = json.loads(text)
        if digest(body) != item["sha256"] or body["metadata"]["fold_recipe_id"] != fold_id:
            raise ValueError("Corrupt fold record")
        payload = codec.checked_bytes(body, prepared)
        roles.append(body["metadata"]["prediction_role"])
        result.append((RecordRef(path, item["id"]), body, payload))
    expected = {"outer_test"}
    if recipe["task_type"] == "binary_classification" and recipe.get("binary_threshold_policy", "inner_oof_f1") == "inner_oof_f1":
        expected.add("inner_oof_binary_threshold")
    if len(roles) != len(expected) or set(roles) != expected:
        raise ValueError("Fold prediction roles differ")
    return result


def all_recipes(phase, *, dataset_id=None):
    """Materialize and conflict-check the full set before a caller selects a single fold."""
    return list(iter_unique_recipes(phase, dataset_id=dataset_id))


def iter_unique_recipes(phase, *, dataset_id=None):
    """Stream distinct recipes. Consumers must exhaust the iterator before publishing.

    A legacy marker and a SQLite entry may describe the same fold. Remember
    only their digests, since each decoded recipe may contain a large feature
    inventory. Different attempts for one arm and fold still fail the export.
    """
    from decisionlift.evaluations.common.cohorts import arm_recipe_id

    legacy = (json.loads(p.read_text(encoding="utf-8"))["recipe"]
              for p in sorted(paths.results_dir("cv_folds", phase=phase).glob("*.json")))
    if dataset_id is not None:
        legacy = (r for r in legacy if r.get("dataset_id") == dataset_id)
    seen = {}
    for recipe in chain(legacy, recipes(phase, dataset_id=dataset_id)):
        key = (arm_recipe_id(recipe), recipe["outer_fold"])
        identity = digest(recipe)
        if key not in seen:
            seen[key] = identity
            yield recipe
        elif seen[key] != identity:
            raise ValueError(f"Conflicting attempts for {phase} arm {key[0]}, outer fold {key[1]}")


def recipes(phase, *, dataset_id=None):
    if dataset_id is None:
        files = sorted(paths.results_dir("evaluation", phase=phase).glob("*.sqlite3"))
    else:
        path = database(dataset_id, phase)
        files = [path] if path.is_file() else []
    for path in files:
        # Do not keep a shared lease while callers open other records or perform work.
        with _gate(path), readonly(path) as db:
            if not _has_folds(db):
                continue
            rows = db.execute("SELECT recipe FROM folds ORDER BY id").fetchall()
        for (recipe,) in rows:
            yield json.loads(recipe)


def _has_table(db, name):
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def _has_folds(db):
    """Only an empty, interrupted schema creation may be resumed without a folds table."""
    tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "folds" in tables:
        return True
    if (tables in (set(), {"metadata"}, {"metadata", "records"})
            and all(db.execute(f"SELECT 1 FROM {name} LIMIT 1").fetchone() is None for name in tables)):
        return False
    raise ValueError("Evaluation database has no folds table but contains other data")


def save_attribution(body, phase):
    """Supplementary per-fold field attribution, outside record/fold resume identities."""
    path = paths.require_project_output(database(body["dataset_id"], phase))
    key = digest({k: body[k] for k in ("fold_recipe_id", "settings")})
    with _gate(path, write=True), connect(path) as db:
        try:
            db.execute(
                "INSERT INTO field_attribution VALUES (?, ?, ?)",
                (key, body["fold_recipe_id"], canonical_json(body)),
            )
        except sqlite3.IntegrityError as exc:
            raise FileExistsError("Immutable field attribution already exists") from exc
    return key


def attribution_bodies(phase, *, dataset_id=None):
    """Stored attribution bodies; stores written before the table existed yield nothing."""
    if dataset_id is None:
        files = sorted(paths.results_dir("evaluation", phase=phase).glob("*.sqlite3"))
    else:
        path = database(dataset_id, phase)
        files = [path] if path.is_file() else []
    for path in files:
        with _gate(path), readonly(path) as db:
            if not _has_table(db, "field_attribution"):
                continue
            rows = db.execute("SELECT body FROM field_attribution ORDER BY id").fetchall()
        for (body,) in rows:
            yield json.loads(body)


def merge(source, destination, *, timeout=3600):
    """Atomically union immutable records; refuse conflicts without changing destination."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError("Evaluation publication needs distinct source and destination stores")
    # Staging and publication can run in opposite directions. Use one lock order.
    first, second = sorted((source, destination))
    with (
        _gate(first, write=first == destination, timeout=timeout),
        _gate(second, write=second == destination, timeout=timeout),
        readonly(source) as incoming,
    ):
        incoming.execute("BEGIN")
        incoming.verified_prefixes = {}
        if incoming.execute("SELECT value FROM metadata WHERE key='schema'").fetchone() != (
            SCHEMA,
        ):
            raise ValueError("Unknown incoming evaluation store")
        with connect(destination) as local:
            # Source stays on one SQLite snapshot. Validate the expensive payloads
            # before the SQLite writer transaction. The ordered file leases still
            # protect both files from replacement throughout this merge.
            initial_version = local.execute("PRAGMA data_version").fetchone()
            missing = []
            for row in incoming.execute("SELECT id, body, predictions FROM records"):
                body = json.loads(row[1])
                if body["metadata"]["dataset_id"] != Path(destination).stem:
                    raise ValueError("Incoming evaluation dataset differs")
                try:
                    decoded = codec.checked(incoming, body, row[2])
                except ValueError as exc:
                    raise ValueError("Corrupt incoming predictions") from exc
                prior = local.execute(
                    "SELECT id, body, predictions FROM records WHERE id=?", (row[0],)
                ).fetchone()
                if prior == row:
                    # Identical bytes can refer to a corrupt local prefix.
                    # Verify it independently, but only decompress the suffix once.
                    codec.encoded(local, prior[2])
                elif prior is not None and _logical(local, prior) != (row[0], row[1], decoded):
                    raise ValueError("Conflicting immutable evaluation record")
                if prior is None:
                    missing.append(row[0])
            local.execute("BEGIN IMMEDIATE")
            if local.execute("PRAGMA data_version").fetchone() == initial_version:
                for key in missing:
                    row = incoming.execute("SELECT id, body, predictions FROM records WHERE id=?", (key,)).fetchone()
                    # Already verified above in the same incoming read transaction.
                    # Copy encoded payloads with their verified prefix directly.
                    prepared = codec.for_merge(incoming, json.loads(row[1]), row[2])
                    _insert_prepared(local, key, row[1], prepared)
            else:
                # A writer committed during validation. Compare again under lock
                # before accepting its rows, including same-key conflicts.
                for row in incoming.execute("SELECT id, body, predictions FROM records"):
                    row = _logical(incoming, row)
                    prior = local.execute("SELECT id, body, predictions FROM records WHERE id=?", (row[0],)).fetchone()
                    if prior is None:
                        _insert(local, row)
                    elif _logical(local, prior) != row:
                        raise ValueError("Conflicting immutable evaluation record")
            for row in incoming.execute("SELECT id, recipe, records FROM folds"):
                recipe = json.loads(row[1])
                if digest(recipe) != row[0] or recipe["dataset_id"] != Path(destination).stem:
                    raise ValueError("Invalid incoming fold identity")
                for ref in json.loads(row[2]):
                    record = local.execute(
                        "SELECT body FROM records WHERE id=?", (ref["id"],)
                    ).fetchone()
                    if record is None or digest(json.loads(record[0])) != ref["sha256"]:
                        raise ValueError("Missing or corrupt incoming fold record")
                prior = local.execute(
                    "SELECT id, recipe, records FROM folds WHERE id=?", (row[0],)
                ).fetchone()
                if prior is not None and prior != row:
                    raise ValueError("Conflicting completed evaluation fold")
                local.execute("INSERT OR IGNORE INTO folds VALUES (?, ?, ?)", row)
            if _has_table(incoming, "field_attribution"):
                for row in incoming.execute("SELECT id, fold_recipe_id, body FROM field_attribution"):
                    body = json.loads(row[2])
                    if (
                        body.get("dataset_id") != Path(destination).stem
                        or body.get("fold_recipe_id") != row[1]
                        or digest({k: body.get(k) for k in ("fold_recipe_id", "settings")}) != row[0]
                    ):
                        raise ValueError("Invalid incoming field attribution identity")
                    prior = local.execute(
                        "SELECT id, fold_recipe_id, body FROM field_attribution WHERE id=?",
                        (row[0],),
                    ).fetchone()
                    if prior is not None and prior != row:
                        raise ValueError("Conflicting field attribution")
                    local.execute("INSERT OR IGNORE INTO field_attribution VALUES (?, ?, ?)", row)
    return "merged"
