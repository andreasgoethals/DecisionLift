"""B5 v3 reuses every unaffected fit, even in a mixed-version evidence store."""

import pytest

from decisionlift.evaluations.common import cohorts, qualification
from decisionlift.platform.vsc import benchmark_jobs


@pytest.mark.parametrize("model,revision,expected", [
    ("linear", 2, 3780), ("linear", 3, 7938), ("catboost", 2, 7560),
    ("tabpfn_3_5", 2, 7560), ("causilo_1_5", 2, 7560),
])
def test_run_only_new_or_replaced_fits(model, revision, expected):
    plan = benchmark_jobs.plan("B5", model, b5_revision=revision, cohort="open_weight")
    assert len(plan["arms"]) == expected
    assert not plan["excluded_arms"]
    assert sorted(i for t in plan["tasks"] for i in t["arms"]) == list(range(expected))
    benchmark_jobs._check_feature_scope(plan)
    assert all(a["b5_fit_version"] == revision for a in plan["arms"])
    if revision == 3:
        assert len({a["dataset_id"] for a in plan["arms"]}) == 9
        assert all(a["regression_estimator"] == "ridge" for a in plan["arms"])
        disguised = dict(plan["arms"][0], b5_fit_version=2)
        disguised.pop("regression_estimator")
        with pytest.raises(ValueError, match="outside"):
            benchmark_jobs._check_feature_scope({**plan, "arms": [disguised], "b5_revision": 2})
    else:
        assert all(a["training_size"] in (32, 64) and "regression_estimator" not in a for a in plan["arms"])
    with pytest.raises(ValueError, match="outside"):
        benchmark_jobs._check_feature_scope({**plan, "arms": [{"phase": "B5"}]})
    with pytest.raises(ValueError, match="production"):
        benchmark_jobs.plan("B5", model, b5_revision=revision, profile_fold=True)
    with pytest.raises(ValueError, match="production"):
        benchmark_jobs.plan("B1", model, b5_revision=revision)
    if model != "linear":
        with pytest.raises(ValueError, match="linear-only"):
            benchmark_jobs.plan("B5", model, b5_revision=3)


def test_current_cohort_preserves_unchanged_arms_and_excludes_replaced_recipes():
    def selected(model, task, n):
        records = [dict(model_id=model, task_type=task, feature_set="non_text",
                        representation_recipe={"experiment_versions": {"B5": v},
                                               "subsample": {"training_size": n}}) for v in (1, 2, 3)]
        winners = list(cohorts.cohort_recipes(records, {"decision_model_versions": []}, {}))
        assert len(winners) == 1
        return winners[0]["representation_recipe"]["experiment_versions"]["B5"]
    for size in (32, 64, 256):
        assert selected("linear", "regression", size) == 3
    assert selected("linear", "binary", 256) == 1
    assert selected("catboost", "regression", 256) == 1
    assert selected("catboost", "binary", 32) == 2


def test_scoped_profile_review_is_confined_to_b5():
    approval = {"profile_scope": "B5", "production_phases": ["B5"]}
    required = [{"model": "linear", "phase": p} for p in ("B1", "B5", "B5")]
    review = qualification._review_profiles
    assert review(approval, required[1], required, ["linear"]) == required[1:]
    for changes in ({"extends": "other"}, {"identity_bridges": ["x"]},
                    {"production_phases": ["B5", "B1"]}, {"profile_scope": "B1"}):
        with pytest.raises(ValueError, match="scoped B5"):
            review({**approval, **changes}, required[1], required, ["linear"])
    with pytest.raises(ValueError, match="scoped B5"):
        review(approval, required[0], required, ["linear"])
    with pytest.raises(ValueError, match="witnesses"):
        review(approval, required[1], required, ["linear", "other"])
    assert review({}, required[1], required, ["linear"]) == required


def test_verify_cli_checks_only_scoped_profiles(monkeypatch, capsys):
    import json
    import sys

    rows = [{"model": "linear", "phase": p} for p in ("B1", "B5", "B5")]
    scope = {"profile_scope": "B5", "production_phases": ["B5"]}
    checked = []
    monkeypatch.setattr(qualification, "acceptance_chain", lambda *a, **k: [("path", scope)])
    monkeypatch.setattr(qualification, "profile_plan", lambda **k: rows)
    monkeypatch.setattr(qualification, "qualified_predictor_list", lambda chain: ["linear"])
    monkeypatch.setattr(qualification, "benchmark_evidence", lambda paths, arm, **k: checked.append(arm))
    monkeypatch.setattr(sys, "argv", ["qualification", "--acceptance", "scoped.json"])
    qualification.main()
    assert checked == [rows[1]]
    assert json.loads(capsys.readouterr().out)["required_profiles"] == 2
