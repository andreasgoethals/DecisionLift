"""Reproduce the original and revised B5 scores from the same immutable prediction tree."""

import json
from dataclasses import replace

import pandas as pd
import pytest

from decisionlift import suites
from decisionlift.core import registry
from decisionlift.core.utils.serialization import digest
from decisionlift.reporting import site
from decisionlift.results import ScoreRecord, artifacts, fetch, scoring, summaries, verification

DATASET = "REG_TEXT_BOOK_READABILITY"
COMPONENT = "e5_small_v2"
ARM = "non_text_plus_frozen_e5"


@pytest.fixture
def panel(tmp_path):
    root = tmp_path / "predictions"
    ids = [f"csv:{i}" for i in range(4)]
    labels = pd.Series([1., 2., 3., 4.], index=ids)
    labels.attrs.update(task_type="regression", class_order=[])
    folds = {0: set(ids[:2]), 1: set(ids[2:])}
    revision = registry.component_revisions()[COMPONENT]
    data_revision = registry.dataset(DATASET).meta.revision

    def publish(model, sample, version, *, packed=False, only=None, seconds=1):
        for fold, held in folds.items():
            if only is not None and fold != only:
                continue
            test = sorted(held)
            frame = pd.DataFrame({"row_id": test, "prediction": labels.loc[test].tolist()})
            extra = dict(evaluation_version=version, component_revision=revision, dataset_revision=data_revision,
                         execution={"cpu_seconds": seconds, "producer_dirty": False})
            artifacts.write_predictions(root, frame, evaluation="B5", component=COMPONENT, component_kind="embedder",
                                        dataset=DATASET, arm=ARM, predictor=model, fold=fold, task_type="regression",
                                        variant=f"per_column/32+{sample}", extra=extra, packed=packed)

    def score(version=2):
        record, = scoring.score_artifacts(
            root, suite=suites.DEFAULT, evaluation="B5", evaluation_version=version,
            revisions={COMPONENT: revision}, dataset_revisions={DATASET: data_revision},
            labels=lambda _: labels, test_folds=lambda _: folds, commit="1" * 40, dirty=False)
        return ScoreRecord.from_dict(record.to_dict())

    def replay(record):
        return scoring.recompute(record, root, labels=lambda _: labels, test_folds=lambda _: folds)

    return publish, score, replay


@pytest.mark.parametrize("packed", [False, True])
def test_training_range_edition_replaces_both_old_curves_without_mixing(panel, packed):
    publish, score, replay = panel
    publish("linear", "n128_draw0", 1, seconds=100, packed=packed)
    publish("catboost", "n128_draw0", 1, packed=packed)
    publish("catboost", "n32_draw9", 2, packed=packed)
    publish("linear", "n128_draw0+ridge_v2", 2, seconds=20, packed=packed)
    publish("linear", "n32_draw9+ridge_v2", 2, seconds=20, packed=packed)
    old, revised = score(1), score(2)
    with pytest.raises(ValueError, match="missing B5 ridge replacement"):
        score(3)
    publish("linear", "n128_draw0+ridge_v3", 3, packed=packed)
    with pytest.raises(ValueError, match="n32_draw9"):
        score(3)
    publish("linear", "n32_draw9+ridge_v3", 3, only=0, packed=packed)
    with pytest.raises(ValueError, match="every prescribed outer fold"):
        score(3)
    publish("linear", "n32_draw9+ridge_v3", 3, only=1, packed=packed)
    current = score(3)
    assert current.evaluation_version == current.provenance.versions["B5"] == 3
    assert current.cost.cpu_seconds == 8
    assert {(c.predictor, c.feature_set, f["fit_version"]) for c in current.configurations for f in c.per_fold} == {
        ("catboost", "per_column/32+n128_draw0", 1), ("catboost", "per_column/32+n32_draw9", 2),
        ("linear", "per_column/32+n128_draw0+ridge_v3", 3), ("linear", "per_column/32+n32_draw9+ridge_v3", 3)}
    for record in (old, revised):
        assert score(record.evaluation_version).to_dict() == record.to_dict()
        archived = {f["artifact"] for c in record.configurations if c.predictor == "linear" for f in c.per_fold}
        assert not archived.intersection(current.provenance.artifact_checksums)
        assert not replay(record)
    assert not replay(current)
    scoring.check_b5_record(current)
    linear = next(c for c in current.configurations if c.predictor == "linear")
    linear.per_fold[0]["fit_version"] = 2
    with pytest.raises(ValueError, match="fit_version"):
        scoring.check_b5_record(current)
    assert "fit_version" in replay(current)[0]


@pytest.mark.parametrize("packed", [False, True])
def test_reused_fits_ridge_and_archived_ols_replay_independently(panel, packed):
    publish, score, replay = panel
    publish("linear", "n128_draw0", 1, seconds=100, packed=packed)
    publish("catboost", "n128_draw0", 1, packed=packed)
    archive = score(1)
    assert all("fit_version" not in f for c in archive.configurations for f in c.per_fold)
    with pytest.raises(ValueError, match="missing B5 ridge replacement"):
        score()
    publish("linear", "n128_draw0+ridge_v2", 2, only=0, packed=packed)
    with pytest.raises(ValueError, match="every prescribed outer fold"):
        score()
    publish("linear", "n128_draw0+ridge_v2", 2, only=1, packed=packed)
    publish("linear", "n32_draw9+ridge_v2", 2, packed=packed)
    publish("catboost", "n64_draw8", 2, packed=packed)
    current = score()
    assert current.evaluation_version == current.provenance.versions["B5"] == 2
    assert current.cost.cpu_seconds == 8
    assert {(c.predictor, c.feature_set, f["fit_version"]) for c in current.configurations for f in c.per_fold} == {
        ("catboost", "per_column/32+n128_draw0", 1), ("catboost", "per_column/32+n64_draw8", 2),
        ("linear", "per_column/32+n128_draw0+ridge_v2", 2), ("linear", "per_column/32+n32_draw9+ridge_v2", 2)}
    previous = {f["artifact"] for c in archive.configurations if c.predictor == "linear" for f in c.per_fold}
    assert not previous.intersection(current.provenance.artifact_checksums)
    assert not replay(current) and not replay(archive)
    assert score(1).to_dict() == archive.to_dict()
    relabelled = replace(archive, evaluation_version=2, provenance=current.provenance)
    assert replay(relabelled)
    current.configurations[0].per_fold[0]["fit_version"] = 99
    assert "fit_version" in replay(current)[0]


@pytest.mark.parametrize("model,variant,version", [
    ("catboost", "n128_draw0", 2), ("catboost", "n32_draw0", 1), ("linear", "n128_draw0", 2),
    ("linear", "n32_draw0", 1), ("linear", "n128_draw0+ridge_v2", 1),
    ("catboost", "n32_draw9+ridge_v2", 2), ("catboost", "n128_draw0", True),
    ("linear", "n32_draw10+ridge_v2", 2), ("catboost", "n96_draw0", 1), ("catboost", "n128_draw5", 1),
    ("linear", "n32_draw0+ridge_v2", 3), ("linear", "n128_draw0+ridge_v3", 2),
    ("linear", "n128_draw0", 3), ("catboost", "n32_draw0", 3), ("catboost", "n32_draw0+ridge_v3", 3),
])
def test_b5_does_not_accept_an_arbitrary_mix_of_producer_versions(panel, model, variant, version):
    publish, score, _ = panel
    publish(model, variant, version)
    for edition in (2, 3):
        with pytest.raises(ValueError, match="version|B5"):
            score(edition)


def test_b5_classifier_linear_and_other_evaluations_keep_their_own_versions():
    meta = dict(evaluation="B5", evaluation_version=1, task_type="binary_classification", predictor="linear",
                component_revision="A", dataset_revision="B", arm="non_text", variant="n512_draw4")
    scoring._check_revisions(meta, "A", "B", 2)
    scoring._check_revisions(meta, "A", "B", 3)
    scoring._check_revisions({**meta, "variant": "n64_draw9", "evaluation_version": 2}, "A", "B", 3)
    for changed in ({"evaluation": "B1"}, {"dataset_revision": "C"}, {"component_revision": "D"},
                    {"variant": "n512_draw4+ridge_v2"}, {"variant": "n64_draw0"}):
        with pytest.raises(ValueError):
            scoring._check_revisions({**meta, **changed}, "A", "B", 2)


def test_current_suite_requires_training_range_release(tmp_path, panel):
    publish, score, _ = panel
    publish("linear", "n128_draw0+ridge_v2", 2)
    suite = suites.load()
    score(2).write(tmp_path)
    assert verification.verify_records(tmp_path, suite, COMPONENT, None, records_only=True)[1] == 1
    publish("linear", "n128_draw0+ridge_v3", 3)
    score(3).write(tmp_path)
    assert verification.verify_records(tmp_path, suite, COMPONENT, None, records_only=True)[1] == 0
    for version in (0, True, 4):
        with pytest.raises(ValueError, match="Unknown B5 version"):
            score(version)


def test_only_the_installed_archive_inventory_can_exempt_a_stale_release(tmp_path, panel, monkeypatch):
    publish, score, _ = panel
    publish("catboost", "n512_draw0", 1)
    old = score(1)
    suite = suites.load()
    path = old.write(tmp_path)

    def verify():
        return verification.verify_records(tmp_path, suite, COMPONENT, None, records_only=True)[1]

    assert verify() == 1
    documents = registry.suite_documents()
    inventory = {path.relative_to(tmp_path / suite.name).as_posix(): artifacts.sha256_file(path)}
    documents[suite.name]["release_identities"]["archived_record_inventories"]["B5.v1"] = digest(inventory)
    monkeypatch.setattr(registry, "suite_documents", lambda *args: documents)
    assert verify() == 0
    assert verification.verify_submission(old, suite, tmp_path)
    path.write_bytes(path.read_bytes() + b" ")
    assert verify() == 1
    old.write(tmp_path)
    fresh = replace(score(), dataset=replace(old.dataset, name="REG_TEXT_VIDEO_GAMES_SALES"))
    second = fresh.write(tmp_path)
    assert verify() >= 1
    with pytest.raises(ValueError, match="mixture"):
        summaries.build(suite, tmp_path)
    inventory[second.relative_to(tmp_path / suite.name).as_posix()] = artifacts.sha256_file(second)
    folder = tmp_path / suite.name / "summaries"
    folder.mkdir()
    (folder / "sources.json").write_text(json.dumps(dict(suite=suite.name, suite_version=suite.version, records=2,
                                                        record_sha256=inventory)))
    artifacts.write_manifest(folder)
    bundle = fetch.stage(suite.name, tmp_path, tmp_path / "bundle")
    assert any("mixes" in p for p in fetch.bundle_problems(bundle, artifacts=False, suite=suite))


def test_label_budget_supports_all_releases_without_cross_estimator_pairs():
    design = {"draws": {32: 1, 128: 1}}
    old = pd.DataFrame([
        ("linear", "predictor", "non_text", "n128_draw0", .1),
        ("dm", "decision", "non_text_plus_both", "n128_draw0", .9),
        ("e", "embedder", ARM, "per_column/32+n128_draw0", .5),
        ("e", "embedder", "non_text_plus_supervised_probe", "probe_per_column+n128_draw0", .4),
    ], columns=["component", "kind", "arm", "variant", "value"]).assign(
        evaluation="B5", dataset="test", status="ok", predictor="linear", task_type="regression", metric="r2")
    current = old.assign(variant=old.variant + "+ridge_v2", value=[.3, .7, .4, .5])
    assert sorted(site._label_budget(old, design).gain) == pytest.approx([.3, .4, .8])
    assert site._label_budget(old, {**design, "version": 2}).empty
    assert site._label_budget(current, {**design, "version": 1}).empty
    assert sorted(site._label_budget(pd.concat([old, current]), design).gain) == pytest.approx([.1, .2, .4])
    assert site._label_budget(pd.concat([old, current.iloc[1:]]), design).empty
    assert site._label_budget(pd.concat([old, current.iloc[:1]]), design).empty
    guarded = old.assign(variant=old.variant + "+ridge_v3", value=[.5, .6, .7, .8])
    combined = pd.concat([old, current, guarded])
    assert sorted(site._label_budget(combined, design).gain) == pytest.approx([.1, .2, .3])
    for version, gains in ((1, [.3, .4, .8]), (2, [.1, .2, .4]), (3, [.1, .2, .3])):
        assert sorted(site._label_budget(combined, {**design, "version": version}).gain) == pytest.approx(gains)
    for partial in (guarded.iloc[:1], guarded.iloc[1:]):
        assert site._label_budget(pd.concat([old, current, partial]), design).empty
    assert site._label_budget(current, {**design, "version": 3}).empty
    small = current.assign(variant=current.variant.str.replace("n128", "n32"))
    assert set(site._label_budget(pd.concat([old, small]), design).training_size) == {32}
    assert site._label_budget(small.assign(task_type="binary_classification", metric="roc_auc"), design).empty


def test_budget_must_match_score_inventory():
    rows = pd.DataFrame([dict(evaluation="B5", component="a", dataset="d", sha256="hash", evaluation_version=1)])
    src = {"records": 1, "record_sha256": {"B5/a/d.json": "hash"}}
    summaries.check_inventory(rows, dict(src, label_budget={"version": 1}))
    summaries.check_inventory(rows, dict(src, suite=suites.DEFAULT))
    subset = rows.assign(evaluation="B1")
    limited = {"records": 1, "record_sha256": {"B1/a/d.json": "hash"}}
    summaries.check_inventory(subset, dict(limited, label_budget={"version": 2}))
    summaries.check_inventory(subset, dict(limited, label_budget={"version": 3}))
    summaries.check_inventory(rows.assign(evaluation_version=3), dict(src, label_budget={"version": 3}))
    with pytest.raises(ValueError, match="budget version"):
        summaries.check_inventory(subset, dict(limited, label_budget={"version": 4}))
    with pytest.raises(ValueError, match="budget version"):
        summaries.check_inventory(rows.drop(columns=["evaluation_version"]), dict(src, label_budget={"version": 1}))
    with pytest.raises(ValueError, match="Missing B5"):
        summaries.check_inventory(rows.assign(evaluation_version=2), dict(src, suite=suites.DEFAULT))
    with pytest.raises(ValueError, match="Invalid B5"):
        summaries.check_inventory(rows, dict(src, label_budget="invalid"))
    with pytest.raises(ValueError, match="budget version"):
        summaries.check_inventory(rows, dict(src, label_budget={"version": 2}))


def test_portable_budget_grids_and_gap_amendment():
    from decisionlift.evaluations.common import data_efficiency

    for version, cfg in [(1, data_efficiency.legacy_config()), (2, data_efficiency.legacy_config(version=2)),
                         (3, data_efficiency.config())]:
        plan = suites.load().budget_plan(version)
        assert plan["curves"] == cfg["curves"]
        assert plan["draws"] == {str(n): data_efficiency.draws_for(n, cfg) for n in cfg["training_sizes"]}
    assert site._minimum_gap({}) == 0.02
    assert site._minimum_gap({"headroom_rule": "positive_gap_v2"}) == 0
    with pytest.raises(ValueError, match="headroom rule"):
        site._minimum_gap({"headroom_rule": "unknown"})
