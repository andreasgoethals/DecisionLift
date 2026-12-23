"""Retire superseded B5 linear regression folds from one idle PROJECT dataset.

Run on a CPU maintenance allocation after retiring all worker copies. Supply an
independent, closed snapshot of the B5 results directory (evaluation/ and
predictions/) taken after v3 was scored and before any deletion. Keep that
snapshot for historical replay. Review the default preview, then repeat with
--apply DIGEST. A retry accepts only whole databases in the exact before or
after state. Score records, historical releases and recovery files are read only.
"""

import argparse
import hashlib
import io
import json
import math
import os
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from dataclasses import replace
from pathlib import Path

import pandas as pd

from decisionlift.core import registry
from decisionlift.core.utils import paths
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import digest
from decisionlift.evaluations.common import campaign, cohorts, data_efficiency, predictions
from decisionlift.evaluations.common.cache_lock import transaction_lock
from decisionlift.evaluations.common.cv_lock import locked_ranges
from decisionlift.platform.vsc.maintenance import reject_links, require_idle_vsc
from decisionlift.results import (
    artifacts,
    packed_predictions,
    prediction_index,
    score_batches,
    scoring,
    store,
)
from decisionlift.results.schema import ScoreRecord
from decisionlift.results.verification import provenance_problems

SUITE = "decisionlift-v1"
PRIVATE = {"metadata": "key", "folds": "id", "records": "id", "field_attribution": "id"}
PACK = {"folds": "member"}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _closed(path):
    path = reject_links(path)
    _require(path.is_file() and path.stat().st_nlink == 1, f"Missing or shared file: {path}")
    for suffix in ("-journal", "-wal", "-shm"):
        _require(not reject_links(str(path) + suffix).exists(), f"Open or interrupted store: {path}")
    return path


def _stamp(path):
    stat = _closed(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _fingerprints(db, tables, remove):
    """Hash the schema and every stored byte, including unrelated results and orphan records."""
    schema = db.execute("SELECT type,name,sql FROM sqlite_schema ORDER BY type,name").fetchall()
    if "records" in tables and any(n == "parquet_prefixes" for _, n, _ in schema):
        tables = {**tables, "parquet_prefixes": "sha256"}
    _require({name for kind, name, _ in schema if kind == "table"} == set(tables)
             and all(kind == "table" or (kind == "index" and sql is None) for kind, _, sql in schema),
             "Unexpected SQLite schema or trigger")
    _require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "Corrupt SQLite store")
    before = hashlib.sha256(digest(schema).encode())
    after = before.copy()
    for table, key in tables.items():
        wanted = remove.get(table, set())
        seen = set()
        for row in db.execute(f"SELECT * FROM {table} ORDER BY {key}"):
            item = digest([table, *[{"blob": hashlib.sha256(v).hexdigest()} if isinstance(v, bytes) else v
                                    for v in row]]).encode()
            before.update(item)
            if row[0] in wanted:
                seen.add(row[0])
            else:
                after.update(item)
        _require(wanted == seen, f"Missing retirement keys in {table}")
    return before.hexdigest(), after.hexdigest()


def _update(path, tables, remove, signatures):
    """Each local transaction commits only after every retained row has been checked."""
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=0)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA synchronous=FULL")
        _require(db.execute("PRAGMA journal_mode").fetchone() == ("delete",), "Unexpected journal mode")
        with db:
            db.execute("BEGIN IMMEDIATE")
            current = _fingerprints(db, tables, {})[0]
            _require(current in signatures, f"Changed store: {path}")
            if current != signatures[1]:
                for table, keys in remove.items():
                    sql = f"DELETE FROM {table} WHERE {tables[table]}=?"
                    changed = db.executemany(sql, ((k,) for k in keys)).rowcount
                    _require(changed == len(keys), "Wrong deletion count")
                _require(_fingerprints(db, tables, {})[0] == signatures[1], "Retained evidence changed")
        if db.execute("PRAGMA freelist_count").fetchone()[0]:
            db.execute("VACUUM")
            _require(_fingerprints(db, tables, {})[0] == signatures[1], "Compacted evidence changed")


def _grid(dataset):
    arms = campaign.benchmark_plan(cohort="open_weight", only_phase="B5")
    plan, required = {}, defaultdict(set)
    for arm in arms:
        if arm["dataset_id"] != dataset or arm.get("unsupported_reason") or arm.get("width_status") == "unsupported_width":
            continue
        spec = campaign.prediction_artifact_spec(arm)
        required[spec["component"]].add((spec["arm"], arm["model"], spec["variant"]))
        if arm["model"] != "linear" or arm.get("regression_estimator") != "ridge":
            continue
        _require(arm["b5_fit_version"] == 3 and spec["variant"].endswith("+ridge_v3"), "Expected B5 v3")
        key = _arm(arm)
        _require(key not in plan, "Ambiguous B5 arm")
        plan[key] = spec
    _require(plan, "No B5 v3 linear regression grid for this dataset")
    return plan, required


def _arm(row):
    return tuple(row.get(k) for k in ("feature_set", "provider", "encoder", "pca_scope", "pca_components",
                                      "probe_view", "training_size", "draw"))


def _accepted(path, dataset, component, required, root):
    _closed(path.with_name(score_batches.NAME) if score_batches.packed(path.parent) else path)
    record = ScoreRecord.read(path)
    linear = tuple(c for c in record.configurations if c.predictor == "linear")
    evaluation = registry.evaluation("B5")
    _require(record.suite == SUITE and record.evaluation == "B5" and record.dataset.name == dataset
             and record.evaluation_version == evaluation.version() == record.provenance.versions.get("B5") == 3
             and record.component.name == component and record.provenance.dirty is False
             and record.dataset.revision == registry.dataset(dataset).meta.revision
             and record.component.revision == registry.component_revision(registry.component(component), required=True)
             and not provenance_problems(record), f"Wrong release or provenance: {path}")
    _require({c.key for c in record.configurations if c.status == "ok"} >= required
             and {c.key for c in linear} == {key for key in required if key[1] == "linear"}
             and all(c.status == "ok" and len(c.per_fold) == 5
                     and all(f["fit_version"] == 3 for f in c.per_fold) for c in linear),
             f"Incomplete B5 v3 linear scores: {path}")
    errors = scoring.recompute(replace(record, configurations=linear), root,
                               labels=scoring.dataset_labels, test_folds=evaluation.test_folds)
    _require(not errors, f"Independent B5 replay failed: {errors[:1]}")
    return record


def _paired_identity(recipe):
    settings = cohorts.scientific_settings(recipe["estimator_settings"])
    settings.pop("b5_regression", None)
    rep = dict(recipe["representation_recipe"])
    rep.pop("experiment_versions")
    sample = dict(rep["subsample"])
    sample.pop("preparation", None)  # Identical samples may have been prepared on CPU.
    return digest(dict(recipe, estimator_settings=settings, checkpoint_id=None,
                       representation_recipe=dict(rep, subsample=sample)))


def _member(root, spec, dataset, fold, version):
    variant = spec["variant"].removesuffix("+ridge_v3") + ("" if version == 1 else f"+ridge_v{version}")
    keys = dict(spec, variant=variant, predictor="linear", dataset=dataset, fold=fold)
    keys.pop("component_kind")
    return artifacts.prediction_path(root, **keys), keys


def _check_pair(db, recipe, ref, spec, version, root, record, cfg):
    fold_id = digest(recipe)
    rid = ref["id"]
    row = db.execute("SELECT body,predictions FROM records WHERE id=?", (rid,)).fetchone()
    _require(row is not None, f"Missing completion record: {rid}")
    body, payload = row
    from decisionlift.results.prediction_codec import unpack

    payload = unpack(db, payload)
    body = json.loads(body)
    meta = body["metadata"]
    settings = recipe["estimator_settings"]
    ridge = data_efficiency.regression_recipe(cfg, version) if version > 1 else None
    _require(recipe["schema"] == "resumable-cv-v1" and body["schema_version"] == 2
             and meta["fold_recipe_id"] == fold_id and meta["prediction_role"] == "outer_test"
             and meta["n_train"] == recipe["representation_recipe"]["subsample"]["training_size"]
             and (version > 1 or meta["n_train"] >= 128)
             and digest(body) == ref["sha256"]
             and hashlib.sha256(payload).hexdigest() == body["predictions"]["sha256"]
             and settings.get("b5_regression") == ridge
             and recipe["checkpoint_id"] == digest(cohorts.scientific_settings(settings))
             and body["run"]["versions"]["B5"] == version
             and all(meta[k] == recipe[k] for k in ("dataset_id", "model_id", "checkpoint_id", "feature_set",
                     "data_identity", "feature_input_identity",
                     "representation_recipe", "feature_artifact_ids", "split_id", "outer_fold", "estimator_settings")),
             f"Broken B5 completion record: {rid}")
    member, keys = _member(root, spec, recipe["dataset_id"], recipe["outer_fold"], version)
    frame, public, _ = artifacts.read_predictions_with_checksum(member)
    _require(all(public[k] == v for k, v in keys.items()) and public["component_kind"] == spec["component_kind"]
             and public["fold_recipe_id"] == fold_id and public["evaluation_version"] == version
             and public["task_type"] == "regression" and public["predictor_checkpoint"] == recipe["checkpoint_id"]
             and public["split_id"] == recipe["split_id"]
             and public["feature_artifact_ids"] == recipe["feature_artifact_ids"]
             and public["dataset_revision"] == record.dataset.revision
             and public["component_revision"] == record.component.revision,
             f"Wrong B5 evidence: {member}")
    if version == 3:
        commit = body["run"]["commit"]
        sources = record.provenance.versions.get("prediction_source_commits")
        _require(isinstance(commit, str) and re.fullmatch(r"[a-f0-9]{40}", commit) and commit != "0" * 40
                 and isinstance(sources, list) and commit in sources and body["run"]["dirty"] is False
                 and public["execution"]["producer_commit"] == commit
                 and public["execution"]["producer_dirty"] is False,
                 "Unverified B5 replacement producer")
    private = pd.read_parquet(io.BytesIO(payload), columns=["row_id", "prediction", "y_true"])
    labels = scoring.dataset_labels(recipe["dataset_id"])
    _require(private[["row_id", "prediction"]].equals(frame)
             and (private.y_true.to_numpy() == labels.loc[frame.row_id].to_numpy()).all()
             and body["scores"]["n_observations"] == len(frame)
             and math.isclose(body["scores"]["metrics"]["r2"], scoring.score(frame, labels, public),
                              abs_tol=scoring.TOLERANCE, rel_tol=0),
             f"Private and published predictions disagree: {rid}")
    return member


def _deletions(dataset, recovery, plan, records):
    private = Path("evaluation") / f"{dataset}.sqlite3"
    targets = defaultdict(lambda: defaultdict(set))
    folds, references, versions = {}, Counter(), Counter()
    cfg = data_efficiency.config()
    root = recovery / "predictions"
    members, active = set(), set()
    for component, record in records.items():
        cell = artifacts.prediction_cell(root, "B5", component, dataset)
        members.update(packed_predictions.members(cell / packed_predictions.NAME))
        active.update(record.provenance.artifact_checksums)
        active.update(f["artifact"] for c in record.configurations for f in c.per_fold if "artifact" in f)
    with predictions.readonly(recovery / private) as db:
        _require(db.execute("SELECT value FROM metadata WHERE key='schema'").fetchone() == (predictions.SCHEMA,),
                 "Unexpected evaluation store")
        for ident, raw, refs in db.execute("SELECT id,recipe,records FROM folds"):
            recipe, refs = json.loads(raw), json.loads(refs)
            references.update(r["id"] for r in refs)
            if recipe["model_id"] != "linear" or recipe["task_type"] != "regression":
                continue
            arm = _arm(cohorts.recipe_fields(recipe))
            if arm not in plan:
                continue
            version = recipe["representation_recipe"]["experiment_versions"]["B5"]
            key = arm, recipe["outer_fold"], version
            _require(key not in folds and len(refs) == 1 and ident == digest(recipe)
                     and recipe["dataset_id"] == dataset and type(version) is int and version in (1, 2, 3)
                     and recipe["outer_fold"] in range(5), "Ambiguous or invalid B5 completion")
            folds[key] = recipe, refs[0]
        for arm, spec in plan.items():
            record = records[spec["component"]]
            for fold in range(5):
                _require((arm, fold, 3) in folds, "Missing replacement fold")
                current = folds[arm, fold, 3][0]
                for version in (3, 2, 1):
                    if (arm, fold, version) not in folds:
                        member, _ = _member(root, spec, dataset, fold, version)
                        _require(member not in members, f"Missing completion for packed member: {member}")
                        continue
                    recipe, ref = folds[arm, fold, version]
                    _require(_paired_identity(recipe) == _paired_identity(current), "Replacement inputs differ")
                    member = _check_pair(db, recipe, ref, spec, version, root, record, cfg)
                    if version == 3:
                        continue
                    relative = member.relative_to(root).as_posix()
                    _require(references[ref["id"]] == 1 and relative not in active,
                             "Superseded fold is still referenced")
                    cell = member.parents[2]
                    targets[cell.relative_to(recovery) / packed_predictions.NAME]["folds"].add(
                        member.relative_to(cell).as_posix())
                    targets[private]["folds"].add(digest(recipe))
                    targets[private]["records"].add(ref["id"])
                    versions[version] += 1
        _require(versions, "No superseded linear regression folds in snapshot")
        attributions = db.execute("SELECT fold_recipe_id FROM field_attribution")
        _require(not any(k in targets[private]["folds"] for k, in attributions),
                 "Field attribution still references a targeted fold")
    return targets, versions


def _idle(base, dataset):
    require_idle_vsc(allow_current=True)
    allocation = Path(os.environ.get("VSC_SCRATCH_GPFS1", ""))
    _require(allocation.is_absolute() and allocation.is_dir(), "Cannot check worker scratch allocation")
    scratch = reject_links(allocation / "decisionlift-work")
    for runtime in scratch.iterdir() if scratch.exists() else ():
        copy = runtime / base.relative_to(paths.durable_project_override()) / "evaluation" / f"{dataset}.sqlite3"
        _require(not reject_links(copy).exists(), f"Retire the restart workspace first: {copy}")


def retire(dataset, recovery, *, apply=None):
    plan, required = _grid(dataset)
    base = reject_links(paths.results_dir(phase="B5"))
    index = prediction_index.dataset_index(base / "predictions" / "B5", dataset)
    _require(not reject_links(index).exists(), "Retirement must precede sealing the B5 dataset")
    durable = paths.durable_project_override()
    _require(durable and base == durable / paths.PROJECT_NAME / paths.OUTPUT_DIR_NAME / paths.result_relative("B5")
             and paths.fold_predictions_dir("B5") == base / "predictions", "Expected durable PROJECT results")
    recovery = reject_links(recovery).resolve(strict=True)
    _require(not recovery.is_relative_to(base) and not base.is_relative_to(recovery), "Separate recovery copy required")
    _idle(base, dataset)
    with ExitStack() as locks:
        def lock(path):
            locks.enter_context(file_lock(reject_links(path), timeout=0))

        private = predictions.database(dataset, "B5")
        project = durable / paths.PROJECT_NAME
        lock(project / ".publication-locks" / (digest(private.relative_to(project).as_posix()) + ".lock"))
        stripes = reject_links(base / "cv_locks" / dataset)
        locks.enter_context(locked_ranges(stripes))
        _require(not stripes.with_name(f".{dataset}.cutover.pending").exists(), "Unfinished CV lock cutover")
        reject_links(private.with_name(f".{private.name}.transactions.lock"))
        locks.enter_context(transaction_lock(private, write=True, timeout=0))
        _require(not any((base / "cv_folds").glob("*.json")), "Legacy completion markers remain")
        records, releases = {}, {}
        files = [private.relative_to(base)]
        snapshots = {recovery / files[0]: _stamp(recovery / files[0])}
        scores = reject_links(project / "results")
        for component in sorted({s["component"] for s in plan.values()}):
            path = scores / SUITE / "B5" / component / f"{dataset}.json"
            cell = artifacts.prediction_cell(base / "predictions", "B5", component, dataset)
            lock(store.component_lock_path(scores, path.parent))
            for root, item in ((scores, path), (base / "predictions", cell)):
                lock(store.lock_path(root, hashlib.sha256(item.relative_to(root).as_posix().encode()).hexdigest()))
            files.append((cell / packed_predictions.NAME).relative_to(base))
            physical = path.with_name(score_batches.NAME) if score_batches.packed(path.parent) else path
            snapshots[physical] = _stamp(physical)
            snapshots[recovery / files[-1]] = _stamp(recovery / files[-1])
            for folder in (base, recovery):
                _closed(folder / files[-1])
                _require(not any((folder / files[-1].parent).rglob("*.parquet")), "Loose prediction files remain")
            records[component] = _accepted(path, dataset, component, required[component], recovery / "predictions")
            releases[component] = store.record_sha256(path)
        targets, versions = _deletions(dataset, recovery, plan, records)
        proof = dict(dataset=dataset, base=str(base), recovery=str(recovery), scores=releases, stores={})
        pending = []
        for rel in reversed(files):  # Publish private completion changes last.
            tables = PRIVATE if rel == files[0] else PACK
            remove = targets.get(rel, {})
            _require(not (base / rel).samefile(recovery / rel), "Recovery and live database are the same file")
            with predictions.readonly(_closed(recovery / rel)) as db:
                states = _fingerprints(db, tables, remove)
            with predictions.readonly(_closed(base / rel)) as db:
                live = _fingerprints(db, tables, {})[0]
            _require(live in states, f"Snapshot differs from live evidence: {rel}")
            keys = digest({k: sorted(v) for k, v in remove.items()})
            proof["stores"][rel.as_posix()] = dict(states=states, keys=keys, folds=len(remove.get("folds", ())))
            if remove:
                pending.append((base / rel, tables, remove, states))
        reviewed = digest(proof)
        _require(all(_stamp(p) == stamp for p, stamp in snapshots.items()), "Recovery or release changed")
        if apply is not None:
            _require(reviewed == apply, "Review the current preview digest before applying")
            _idle(base, dataset)
            for update in pending:
                _update(*update)
        return dict(proof, digest=reviewed, superseded=dict(versions), applied=apply is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("recovery", type=Path)
    parser.add_argument("--apply", metavar="DIGEST")
    print(json.dumps(retire(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
