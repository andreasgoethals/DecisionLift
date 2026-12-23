"""Regression tests: cohort routing, partial component cells, idempotent rescoring, stale
summaries and release-scoped analysis datasets."""

import json
import sys
from dataclasses import replace

import pytest

from decisionlift import cli, suites
from decisionlift.core import registry
from decisionlift.results import store, summaries
from tests.test_decisionlift_framework import TOY_DATASET, plugin_folder  # noqa: F401
from tests.test_results_schema import record

DATASET = "BIN_TEXT_FAKE_JOB_POSTING"


# -- cohort names reach every planning route -----------------------------------------------
def test_suite_cohort_names_resolve_in_generic_group_b_planning(tmp_path):
    from decisionlift.evaluations.B import B1

    assert len(B1.plan("paper")["arms"]) == len(B1.plan("open_weight")["arms"])
    assert cli.plan_cells("decisionlift-v1", "liquid", tmp_path, "B1", cohort="paper")


def test_benchmark_jobs_resolves_an_omitted_cohort(monkeypatch, capsys):
    from decisionlift.evaluations.common.design import cohort_name
    from decisionlift.platform.vsc import benchmark_jobs

    seen = {}

    def plan(phase, model, **options):
        seen.update(options)
        return {"tasks": []}

    monkeypatch.setattr(benchmark_jobs, "plan", plan)
    monkeypatch.setattr(sys, "argv", ["benchmark_jobs", "--phase", "B1", "--model", "linear"])
    benchmark_jobs.main()
    assert seen["cohort"] == cohort_name(None) is not None


def test_executable_arm_counts_exclude_unsupported_arms_and_use_provider_receipts(monkeypatch):
    from decisionlift.evaluations.common import campaign
    from decisionlift.evaluations.common import qualification as q

    def status(phase, *, cohort="registered", provider=None):
        qualified = ["linear"] if provider in (None, "a") else []
        return {"phase": phase, "acceptance": "r.json", "qualified": qualified,
                "pending_qualification": [m for m in ("linear", "catboost") if m not in qualified]}

    monkeypatch.setattr(q, "predictor_qualification", status)
    monkeypatch.setattr(q, "candidate_predictors", lambda phase, cohort: ("linear", "catboost"))
    arms = [{"phase": "B1", "model": "linear", "provider": "a"},
            {"phase": "B1", "model": "linear", "provider": "a", "width_status": "unsupported_width"},
            {"phase": "B1", "model": "linear", "provider": "b"},
            {"phase": "B1", "model": "catboost", "provider": "a"}]
    plan = campaign.phase_qualification("B1", arms, cohort="open_weight")
    assert plan["executable_arm_count"] == 1
    assert plan["pending_qualification_arm_count"] == 2
    _, pending = campaign.production_qualification(arms, cohort="open_weight")
    assert pending == {"catboost": 1, "linear": 1}


# -- component plans distinguish partial cells ---------------------------------------------
def test_a_cell_with_some_planned_configurations_is_partial_not_recorded(tmp_path):
    from decisionlift.evaluations.common import campaign
    from decisionlift.evaluations.common.spec import benchmark_cells
    from decisionlift.results.schema import Component, Configuration, DatasetRef

    expected = benchmark_cells("open_weight")[("B1", "liquid", DATASET)]
    assert len(expected) > 1
    row = record(component=Component("decision", "liquid", registry.decision_models()["liquid"].revision),
                 dataset=DatasetRef(DATASET, registry.datasets()[DATASET].meta.revision))
    template = row.configurations[0]
    configurations = [replace(template, arm=a, predictor=p, feature_set=v) for a, p, v in sorted(expected, key=str)]

    def cell():
        return next(c for c in cli.plan_cells("decisionlift-v1", "liquid", tmp_path, "B1")
                    if c["dataset"] == DATASET)

    replace(row, configurations=tuple(configurations[:1])).write(tmp_path)
    assert cell()["state"] == "partial" and not cell()["present"] and not cell()["conflicts"]
    replace(row, configurations=tuple(configurations)).write(tmp_path)
    assert cell()["state"] == "recorded" and cell()["present"]
    assert isinstance(template, Configuration) and campaign.prediction_artifact_spec


# -- rescoring identical predictions leaves the record alone --------------------------------
def test_rescoring_identical_content_preserves_the_stored_record(tmp_path):
    first = record()
    store.write_record(first, tmp_path)
    before = store.record_bytes(first.path(tmp_path))
    later = replace(first, provenance=replace(first.provenance, created="2026-12-14T09:00:00Z"))
    assert store.write_record(later, tmp_path)[1] == "unchanged"
    assert store.record_bytes(first.path(tmp_path)) == before


def test_summaries_report_score_records_changed_since_collection(tmp_path):
    suite = suites.Suite("toy", 1, "decisionlift.score/1", (), (), ())
    summaries.collect(suite, tmp_path)
    assert summaries.load("toy", tmp_path)["_stale"] == []
    replace(record(), suite="toy").write(tmp_path)
    with pytest.warns(UserWarning, match="since the summaries were collected"):
        tables = summaries.load("toy", tmp_path)
    assert tables["_stale"] == ["added B1/liquid/BIN_TEXT_FAKE_JOB_POSTING.json"]
    assert json.loads((store.summaries_dir("toy", tmp_path) / "sources.json").read_text())["records"] == 0


# -- registering another dataset leaves the release analysis unchanged ----------------------
@pytest.mark.parametrize("selected", [False, True])
def test_an_added_dataset_stays_outside_release_analysis_selections(plugin_folder, selected):  # noqa: F811
    from decisionlift.evaluations.common import components
    from study.learner_scores import planned_design

    release = planned_design().datasets
    plugin_folder("datasets", "toy_reviews", TOY_DATASET.replace("selected=False", f"selected={selected}"))
    assert planned_design().datasets == release
    from study import group_b_views

    assert "BIN_TEXT_TOY_REVIEWS" not in group_b_views.text_column_counts()
    from decisionlift.core.utils.config import load_yaml

    assert [e["id"] for e in components.analysis_entries(load_yaml("B1"))] == list(release)
    registered = [e["id"] for e in components.analysis_entries(load_yaml("B1"), cohort="registered")]
    assert ("BIN_TEXT_TOY_REVIEWS" in registered) is selected
