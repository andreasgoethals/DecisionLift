"""Synthetic, independently rescored B5 snapshots. No campaign files or scheduler calls."""

import hashlib
import json
import shutil
from types import SimpleNamespace

import pandas as pd
import pytest

from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import digest, file_sha256
from decisionlift.evaluations.common import data_efficiency, predictions
from decisionlift.evaluations.common.cv_lock import cv_lock
from decisionlift.platform.vsc import b5_retirement as retirement
from decisionlift.platform.vsc import maintenance
from decisionlift.results import artifacts, packed_predictions, scoring
from decisionlift.results.schema import (
    Component,
    Configuration,
    Cost,
    DatasetRef,
    Provenance,
    ScoreRecord,
)


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("VSC_SCRATCH_GPFS1", str(scratch))
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(tmp_path))
    monkeypatch.setattr(paths, "durable_project_override", lambda: tmp_path)
    monkeypatch.setattr(retirement, "require_idle_vsc", lambda **kwargs: None)
    def deny_checkout():
        pytest.fail("The checkout is not the PROJECT score release")

    monkeypatch.setattr(retirement.store, "default_root", deny_checkout)
    labels = pd.Series([float(i) for i in range(10)], index=[f"csv:{i}" for i in range(10)])
    labels.attrs["task_type"] = "regression"
    test = {i: set(labels.index[i * 2:i * 2 + 2]) for i in range(5)}
    evaluation = SimpleNamespace(version=lambda: 3, test_folds=lambda name: test)
    dataset = SimpleNamespace(meta=SimpleNamespace(revision="dataset-r1"))
    monkeypatch.setattr(retirement.registry, "evaluation", lambda name: evaluation)
    monkeypatch.setattr(retirement.registry, "dataset", lambda name: dataset)
    monkeypatch.setattr(retirement.registry, "component_revision", lambda *a, **k: "model-r1")
    monkeypatch.setattr(scoring, "dataset_labels", lambda name: labels)
    arm = dict(dataset_id="toy", model="linear", feature_set="non_text", phase="B5", provider=None,
               training_size=128, draw=0, regression_estimator="ridge", b5_fit_version=3)
    monkeypatch.setattr(retirement.campaign, "benchmark_plan", lambda **kwargs: [arm])
    base = paths.results_dir(phase="B5")
    private = predictions.database("toy", "B5")
    root = base / "predictions"
    cfg = data_efficiency.config()
    folds = []
    lock = base / "cv_locks" / "toy"
    with cv_lock(lock, 1), predictions.connect(private) as db:
        db.execute("INSERT INTO records VALUES (?,?,?)", ("orphan", "{}", b"keep"))
        untouched = dict(model_id="tree", task_type="regression")
        db.execute("INSERT INTO folds VALUES (?,?,?)", (digest(untouched), json.dumps(untouched), "[]"))
        for version in (1, 2, 3):
            settings = ({"b5_regression": data_efficiency.regression_recipe(cfg, version)} if version > 1 else {})
            variant = "n128_draw0" + (f"+ridge_v{version}" if version > 1 else "")
            for fold, ids in test.items():
                rep = dict(subsample=dict(training_size=128, draw=0), experiment_versions={"B5": version})
                recipe = dict(dataset_id="toy", model_id="linear", feature_set="non_text", task_type="regression",
                              schema="resumable-cv-v1", data_identity="source", feature_input_identity="input",
                              outer_fold=fold, estimator_settings=settings, checkpoint_id=digest(settings),
                              representation_recipe=rep, feature_artifact_ids=[], split_id="split")
                ident = digest(recipe)
                frame = artifacts.prediction_frame(sorted(ids), [float(version), 7.0], task_type="regression")
                payload = frame.assign(y_true=labels.loc[frame.row_id].to_numpy()).to_parquet(index=False)
                value = scoring.score(frame, labels, {"task_type": "regression", "class_order": []})
                run = dict(metadata=dict(recipe, fold_recipe_id=ident, prediction_role="outer_test", n_train=128),
                           schema_version=2, scores={"n_observations": len(frame), "metrics": {"r2": value}},
                           run=dict(versions=dict(B5=version), commit="2" * 40, dirty=False),
                           predictions=dict(sha256=hashlib.sha256(payload).hexdigest()))
                rid = f"run-{version}-{fold}"
                db.execute("INSERT INTO records VALUES (?,?,?)", (rid, json.dumps(run), payload))
                refs = [dict(id=rid, sha256=digest(run))]
                db.execute("INSERT INTO folds VALUES (?,?,?)", (ident, json.dumps(recipe), json.dumps(refs)))
                extra = dict(evaluation_version=version, component_revision="model-r1", dataset_revision="dataset-r1",
                             fold_recipe_id=ident, predictor_checkpoint=digest(settings), split_id="split",
                             feature_artifact_ids=[], execution={"producer_commit": "2" * 40, "producer_dirty": False})
                path = artifacts.write_predictions(root, frame, evaluation="B5", component="linear",
                        component_kind="predictor", dataset="toy", arm="non_text", predictor="linear",
                        variant=variant, fold=fold, task_type="regression", extra=extra, packed=True)
                if version == 3:
                    folds.append(dict(fold=fold, fit_version=version, artifact=path.relative_to(root).as_posix(),
                                      sha256=artifacts.prediction_checksum(path), rows=len(frame), score=value,
                                      metric="r2", split_id="split", predictor_checkpoint=digest(settings)))
    pack = path.parents[2] / packed_predictions.NAME
    untouched = pack.parent / "non_text" / "tree" / "fold_0.parquet"
    packed_predictions.put(untouched, b"keep")
    config = Configuration("non_text", "linear", "n128_draw0+ridge_v3", "ok",
                           dict(r2=sum(f["score"] for f in folds) / 5, folds=5), folds)
    provenance = Provenance("1" * 40, {"B5": 3, "prediction_source_commits": ["2" * 40]}, "2026-01-01", dirty=False,
                            artifact_checksums={f["artifact"]: f["sha256"] for f in folds})
    record = ScoreRecord("B5", 3, retirement.SUITE, Component("predictor", "linear", "model-r1"),
                         DatasetRef("toy", "dataset-r1"), (config,), Cost(), provenance)
    score = record.write(tmp_path / paths.PROJECT_NAME / "results")
    backup = tmp_path / "backup"
    shutil.copytree(base, backup)
    return SimpleNamespace(base=base, backup=backup, private=private, pack=pack, score=score,
                           untouched=untouched, lock=lock, scratch=scratch)


def _hashes(s):
    return {f: file_sha256(f) for f in (s.private, s.pack, s.score, *s.backup.rglob("*.sqlite3"))}


def test_delete_only_verified_predecessors_and_resume(snapshot, monkeypatch):
    s = snapshot
    before = _hashes(s)
    plan = retirement.retire("toy", s.backup)
    assert not plan["applied"] and plan["superseded"] == {1: 5, 2: 5}
    with pytest.raises(ValueError, match="preview digest"):
        retirement.retire("toy", s.backup, apply="wrong")
    assert before == _hashes(s)
    update = retirement._update

    def interrupt(path, *args):
        if path == s.private:
            raise RuntimeError("interrupted")
        update(path, *args)

    with monkeypatch.context() as patch:
        patch.setattr(retirement, "_update", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            retirement.retire("toy", s.backup, apply=plan["digest"])
    assert file_sha256(s.pack) != before[s.pack] and file_sha256(s.private) == before[s.private]
    for _ in range(2):
        assert retirement.retire("toy", s.backup, apply=plan["digest"])["applied"]
    with predictions.readonly(s.private) as db:
        ids = {i for i, in db.execute("SELECT id FROM records")}
        assert ids == {"orphan", *(f"run-3-{i}" for i in range(5))}
        assert db.execute("SELECT COUNT(*) FROM folds").fetchone() == (6,)
    assert len(packed_predictions.members(s.pack)) == 6 and packed_predictions.get(s.untouched) == b"keep"
    assert all(before[p] == sha for p, sha in _hashes(s).items() if p not in (s.private, s.pack))


@pytest.mark.parametrize("reason", ["wrong_release", "score", "missing", "backup", "live", "lock",
                                    "scratch", "trigger", "unpaired", "shared", "corrupt", "journal",
                                    "alias", "orphan_pack", "producer", "source_list"])
def test_retirement_refuses_unsafe_or_unverified_evidence(snapshot, reason):
    s = snapshot
    backup = s.backup / s.private.relative_to(s.base)
    if reason in ("wrong_release", "score", "source_list"):
        record = json.loads(s.score.read_text())
        if reason == "wrong_release":
            record["suite"] = "other"
        elif reason == "source_list":
            record["provenance"]["versions"]["prediction_source_commits"] = ["4" * 40]
        else:
            record["configurations"][0]["per_fold"][0]["score"] = -1e8
        s.score.write_text(json.dumps(record))
    elif reason == "missing":
        with predictions.connect(backup) as db:
            db.execute("DELETE FROM folds WHERE records LIKE '%run-3-0%'")
    elif reason in ("live", "backup"):
        with predictions.connect(s.private if reason == "live" else backup) as db:
            db.execute("UPDATE records SET predictions=X'41' WHERE id='orphan'")
    elif reason == "scratch":
        copy = s.scratch / "decisionlift-work" / "worker" / s.private.relative_to(paths.durable_project_override())
        copy.parent.mkdir(parents=True)
        copy.touch()
    elif reason == "trigger":
        with predictions.connect(s.private) as db:
            db.execute("CREATE TRIGGER unsafe AFTER DELETE ON folds BEGIN DELETE FROM records; END")
    elif reason == "unpaired":
        with predictions.connect(backup) as db:
            row = db.execute("SELECT id,recipe FROM folds WHERE records LIKE '%run-2-2%'").fetchone()
            recipe = dict(json.loads(row[1]), split_id="unrelated split")
            db.execute("UPDATE folds SET id=?,recipe=? WHERE id=?", (digest(recipe), json.dumps(recipe), row[0]))
    elif reason == "shared":
        with predictions.connect(backup) as db:
            db.execute("UPDATE folds SET records=(SELECT records FROM folds WHERE records LIKE '%run-1-2%') "
                       "WHERE records='[]'")
    elif reason == "corrupt":
        with predictions.connect(backup) as db:
            db.execute("UPDATE records SET predictions=X'41' WHERE id='run-3-0'")
    elif reason == "journal":
        backup.with_name(backup.name + "-journal").touch()
    elif reason == "alias":
        s.backup = s.backup / ".." / s.base.relative_to(paths.durable_project_override())
    elif reason == "orphan_pack":
        with predictions.connect(backup) as db:
            db.execute("DELETE FROM folds WHERE records LIKE '%run-2-2%'")
    elif reason == "producer":
        with predictions.connect(backup) as db:
            run = json.loads(db.execute("SELECT body FROM records WHERE id='run-3-0'").fetchone()[0])
            run["run"]["commit"] = "3" * 40
            db.execute("UPDATE records SET body=? WHERE id='run-3-0'", (json.dumps(run),))
            refs = [dict(id="run-3-0", sha256=digest(run))]
            db.execute("UPDATE folds SET records=? WHERE records LIKE '%run-3-0%'", (json.dumps(refs),))
    before = _hashes(s)
    if reason == "lock":
        with cv_lock(s.lock, 19), pytest.raises(TimeoutError):
            retirement.retire("toy", s.backup)
    else:
        reasons = {"score": "replay", "wrong_release": "release", "missing": "replacement",
                   "scratch": "workspace", "trigger": "trigger", "unpaired": "inputs differ",
                   "shared": "referenced", "corrupt": "completion", "journal": "interrupted",
                   "alias": "Separate recovery", "orphan_pack": "packed member", "producer": "producer",
                   "source_list": "producer"}
        with pytest.raises(ValueError, match=reasons.get(reason, "Snapshot")):
            retirement.retire("toy", s.backup)
    assert before == _hashes(s)


def test_real_grid_keeps_all_twenty_one_inputs_and_current_producer():
    plan, required = retirement._grid("REG_TEXT_BOOK_READABILITY")
    assert len(plan) in (21 * 41, 21 * 44)
    assert all(spec["variant"].endswith("+ridge_v3") for spec in plan.values())
    assert len({key[:-2] for key in plan}) == 21
    assert sum(map(len, required.values())) == 4 * len(plan)


@pytest.mark.parametrize("directory", ["/data/DecisionLift", "/data/DecisionLift/output/manifests/execution_sources/b",
                                       "/data/JEVPFN/scripts", "/data/5. DecisionLift/work"])
def test_frozen_maintenance_blocks_custom_jobs_in_sibling_checkout(monkeypatch, tmp_path, directory):
    monkeypatch.setattr(paths, "on_cluster", lambda: True)
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path / "DecisionLift/output/manifests/execution_sources/a")
    monkeypatch.setattr(maintenance, "storage_policy_failures", lambda _: [])
    monkeypatch.setenv("SLURM_JOB_ID", "45")
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "mindwell")

    def queue(command, **kwargs):
        if "--clusters=mindwell" in command:
            return "45|decisionlift-maintenance|/data/DecisionLift\n46|creditpfn|/data/CreditPFN\n"
        return f"47|dl-custom|{directory}\n"

    monkeypatch.setattr(maintenance.subprocess, "check_output", queue)
    with pytest.raises(RuntimeError, match=r"maintenance: wice:47$"):
        maintenance.require_idle_vsc(allow_current=True)


@pytest.mark.parametrize("permanent", [False, True])
def test_idle_query_restarts_both_clusters_after_timeout(monkeypatch, permanent):
    monkeypatch.setattr(paths, "on_cluster", lambda: True)
    monkeypatch.setattr(maintenance, "storage_policy_failures", lambda _: [])
    seen = []

    def queue(command, **kwargs):
        cluster = next(arg.split("=")[1] for arg in command if arg.startswith("--clusters="))
        seen.append((cluster, kwargs["timeout"]))
        if cluster == "mindwell" and (permanent or len(seen) == 2):
            raise maintenance.subprocess.TimeoutExpired(command, kwargs["timeout"])
        if len(seen) == 3 and not permanent:
            return "87|decisionlift-worker|/shared/DecisionLift"
        return ""

    monkeypatch.setattr(maintenance.subprocess, "check_output", queue)
    if permanent:
        with pytest.raises(maintenance.subprocess.TimeoutExpired):
            maintenance.require_idle_vsc(allow_current=True)
    else:
        with pytest.raises(RuntimeError, match="wice:87"):
            maintenance.require_idle_vsc(allow_current=True)
    assert seen == [("wice", 30), ("mindwell", 30), ("wice", 60), ("mindwell", 60)]
