"""Paper membership, the independent predictor contract and verified score coverage."""

from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from decisionlift import suites
from decisionlift.core import registry
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.serialization import file_sha256
from decisionlift.evaluations.common.campaign import benchmark_plan
from decisionlift.evaluations.common.qualification import profile_plan
from decisionlift.models.predictors import causilo_1_5, checkpoint_paths
from decisionlift.results import store, summaries
from decisionlift.results.schema import Component, Configuration, DatasetRef
from tests.test_results_schema import record


def test_paper_and_public_predictors_have_separate_membership():
    paper = {"linear", "catboost", "causilo_1_5", "tabpfn_3_5"}  # owner roster, 9 December 2026
    assert set(suites.load().headline["strong_predictors"]["candidates"]) == paper
    assert suites.load().headline["strong_predictors"]["rule"] == "fixed"
    assert {"kumo_tabular", "limix_2", "tabicl_v2", "lightgbm"} <= set(registry.predictors()) - paper
    arms = benchmark_plan(cohort="open_weight")
    assert len(arms) == 76_578
    for phase in ("B1", "B2", "B3", "B5", "B6"):
        assert {a["model"] for a in arms if a["phase"] == phase} == paper
    native = {"tabstar", "ag_mm", "contexttab"}
    assert {a["model"] for a in arms if a["phase"] == "B4"} == native
    profiles = profile_plan(arms=arms, cohort="open_weight")
    assert len(profiles) == 193 and {p["model"] for p in profiles} == paper | native
    assert sum(p["model"] == "linear" and p["phase"] == "B5" for p in profiles) == 14
    assert sum(p["model"] == "causilo_1_5" for p in profiles) == 30
    assert any(p["model"] == "causilo_1_5" and p["dataset_id"] == "MUL_TEXT_WINE_REVIEW" for p in profiles)


@pytest.mark.parametrize(("task", "suffix"), [
    ("binary_classification", "Classifier"), ("multiclass_classification", "Classifier"), ("regression", "Regressor")])
def test_causilo_loads_only_the_verified_pair_with_all_context_rows(task, suffix, tmp_path, monkeypatch):
    cfg = load_yaml("B1/models")["models"]["causilo_1_5"]
    pin = cfg["asset_sources"][0]["revision"]
    assert pin == "4ca2275bae85014a19422e8c18fcf8f24c5c14e1"
    settings = cfg["runtime"]
    for field in ("checkpoints", "inference_configs"):
        path = tmp_path / settings[field][task]["path"]
        assert pin in path.parts
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(field, encoding="utf-8")
        settings[field] = {task: {"path": path.name, "sha256": file_sha256(path)}}
    monkeypatch.setattr(checkpoint_paths, "checkpoint_path", lambda name: path.parent / name)
    from decisionlift.models.predictors import backends
    monkeypatch.setattr(backends, "checkpoint_path", checkpoint_paths.checkpoint_path)
    monkeypatch.setattr(causilo_1_5.importlib, "import_module",
                        lambda _: SimpleNamespace(**{"Causilo" + suffix: lambda **kw: kw}))
    args = causilo_1_5.build(task, settings, None, 100_001)
    assert args == {"checkpoint_path": str(path.parent / "model.safetensors"), "model_version": "1.5",
                    "mode": "default", "device": "cuda", "random_state": settings["seed"], "max_context": None}
    path.write_text("changed settings", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256"):
        causilo_1_5.build(task, settings, None, 100_001)


def test_headline_needs_reviewed_controls_and_scores_even_after_method_qualified(tmp_path):
    release = suites.load()
    dataset = release.datasets[0]
    suite = replace(release, datasets=(dataset,), gates=("0",),
                    headline={**release.headline, "strong_predictors": {"rule": "fixed", "structured_arm": "structured_only",
                                                                       "candidates": ["catboost"]}, "secondary": {}})
    label = DatasetRef(dataset, "1")
    model = Component("decision", "liquid", registry.decision_model("liquid").revision)
    gate = record(evaluation="0", component=model, dataset=DatasetRef(store.ALL_DATASETS, "1"),
                  configurations=(Configuration(arm="qualification", predictor=None, feature_set=None, status="ok", metrics={"accepted": 1}),))
    baseline = record(component=Component("predictor", "catboost", "recipe"), dataset=label,
                      configurations=(Configuration(arm="non_text", predictor="catboost", feature_set=None, status="ok", metrics={"roc_auc": .5}),))
    scored = record(component=model, dataset=label,
                    configurations=(Configuration(arm="non_text_plus_both", predictor="catboost", feature_set=None, status="ok",
                                                  metrics={"roc_auc": .6}),))
    for item in (gate, baseline, scored):
        store.write_record(item, tmp_path)
    review = {"status": "verified", "verifier": "independent-reviewer", "date": "2026-12-07", "method": "held-out replay"}
    digests = {summaries.gate_digest(item): review for item in (gate, scored)}
    def row(attestations):
        tables = summaries.build(replace(suite, attestations=attestations), tmp_path)
        return tables["leaderboard"].set_index("component").loc["liquid"]
    no_gates = summaries.build(replace(suite, gates=(), attestations={}), tmp_path)["leaderboard"].iloc[0]
    assert no_gates.qualification == "not_required"
    assert no_gates.score_review == "pending_review" and pd.isna(no_gates.utility)
    provisional = row(digests)
    assert provisional.observed_utility == pytest.approx(.2)
    # Complete and gate-passing, but the control scores are not yet reviewed: the observed
    # utility is shown as pending review, never as a partial submission.
    assert pd.isna(provisional.utility) and provisional.score_review == "pending_review"
    assert provisional.qualification == "verified" and provisional.coverage_status == "complete"
    digests[summaries.gate_digest(baseline)] = review
    unqualified = {digest: evidence for digest, evidence in digests.items() if digest != summaries.gate_digest(gate)}
    tables = summaries.build(replace(suite, attestations=unqualified), tmp_path)
    pending = row(unqualified)
    # The gate record passed but nobody reviewed it: the real gate status, not a placeholder.
    assert pending.score_review == "pending_review" and pending.qualification == "self_reported"
    assert pending.coverage_status == "complete" and pd.isna(pending.utility)
    assert pending.datasets == pending.eligible_datasets == 1 and pending.observed_utility == pytest.approx(.2)
    assert pending.strong_predictors_used == ""
    for key in ["paired_gains", "predictor_matrix", "rank_agreement"]:
        assert tables[key].empty
    assert "utility" not in set(tables["site_per_dataset"].measure)
    assert tables["_sources"]["headline"]["mean_kendall_tau"] is None
    assert row(digests).utility == pytest.approx(.2)
    changed = replace(scored, configurations=(replace(scored.configurations[0], metrics={"roc_auc": .99}),))
    store.write_record(changed, tmp_path, supersede=True)
    assert pd.isna(row(digests).utility)


def test_b0_plan_uses_the_current_predictor_roster():
    from decisionlift import api

    assert api.plan("B0")["problems"] == []


def test_new_predictive_submission_requires_traceable_evidence(tmp_path):
    from decisionlift.results.verification import verify_submission

    suite = suites.load()
    submitted = record(component=Component("predictor", "linear", "recipe"), dataset=DatasetRef(suite.datasets[0], "1"),
                       configurations=(Configuration(arm="non_text", predictor="linear", feature_set=None,
                                                     status="ok", metrics={"roc_auc": .7}),))
    submitted = replace(submitted, provenance=replace(submitted.provenance, dirty=None))
    assert verify_submission(submitted, suite, tmp_path) == ["New predictive results require a clean, identified source checkout"]
    clean = replace(submitted, provenance=replace(submitted.provenance, commit="1" * 40, dirty=False))
    assert verify_submission(clean, suite, tmp_path) == ["Every measured predictive configuration needs fold evidence"]
    historical = replace(clean, provenance=replace(clean.provenance, origin="historical_conversion"))
    assert "historical conversion" in verify_submission(historical, suite, tmp_path)[0]
