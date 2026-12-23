"""Only coherent B5 timing history may shorten an allocation."""

import hashlib
import json
from copy import deepcopy

import pandas as pd
import pytest

from decisionlift.platform.vsc import b5_walltime as wall


@pytest.fixture
def previous():
    plan = dict(phase="B5", model="tabular", profile_fold=False, threads_per_worker=8,
                route=dict(cluster="mindwell", partition="gpu_b200"), cohort="open_weight",
                roster_sha256="roster", frozen={"git_head": "commit"})
    plan["arms"] = [dict(dataset_id="d", training_size=n, feature_set="view", draw=0)
                    for n in (128, 256)]
    records = [dict(**arm, phase="B5", model_id="tabular", source_commit="commit", encoder=None,
                    provider=None, record_id=f"{i}-{j}", test_rows=100, outer_fold=j, device_workers=1,
                    train_rows=arm["training_size"], seconds=100. + 200*i)
               for i, arm in enumerate(plan["arms"]) for j in range(5)]
    return plan, pd.DataFrame(records)


def single(**changes):
    return {**dict(dataset_id="d", workers=1, gpus=1, size=[500, 7], arms=[0], outer_fold=0,
                   resources={"time_hours": 12, "cpus": 8, "mem_mib": 1000}), **changes}


def test_same_worker_loads_and_array_indices(previous):
    plan, rows = previous
    rows["device_workers"] = 2
    reference = json.loads(json.dumps(wall.history(plan, rows)))
    plan["arms"].extend(dict(plan["arms"][0], training_size=n) for n in (32, 64))
    task = dict(dataset_id="d", workers=2, gpus=1, size=[500, 7], resources={"time_hours": 12},
                arms=[0, 1, 2, 3], worker_arms=[[1, 2, 3], [0]])
    plan["tasks"] = [task, dict(task, outer_fold=0), dict(task, resources={"time_hours": 2})]
    before = deepcopy(plan)
    assert wall.walltime_groups(plan, reference) == {4: [0], 2: [1, 2]}
    assert plan == before
    for other in (dict(task, gpus=2), dict(task, size=[501, 7]), dict(task, worker_arms=[[1], [0]])):
        assert wall.task_hours(plan, other, reference) == 12
    for other in (dict(plan, profile_fold=True), dict(plan, roster_sha256="different"),
                  dict(plan, model="other"), dict(plan, route=dict(cluster="other"))):
        assert wall.task_hours(other, task, reference) == 12
    changed = deepcopy(plan)
    changed["arms"][2]["regression_estimator"] = "ridge"
    assert wall.task_hours(changed, task, reference) == 12
    del reference["rates"]["d"]["256"]
    assert wall.task_hours(plan, task, reference) == 12


def test_apply_reference_changes_only_time_with_shared_resources(previous):
    plan, rows = previous
    reference = wall.history(plan, rows)
    reference["rates"]["d"]["256"]["view"] = 7200.0
    short = single()
    # plan() shares one request between outer folds. The first result must not cap the second.
    plan["tasks"] = [short, dict(short, arms=[1]), dict(short, size=[501, 7])]
    before = deepcopy(plan)
    result = wall.apply_reference(plan, reference)
    assert plan == before
    assert [t["resources"]["time_hours"] for t in result["tasks"]] == [2, 6, 12]
    for task in result["tasks"]:
        task["resources"]["time_hours"] = 12
    assert result == before
    result["arms"][0]["draw"] = 9
    result["tasks"][0]["arms"].append(1)
    assert plan == before


@pytest.mark.parametrize("changes", [
    dict(arms=[False]), dict(arms=[-1]), dict(arms=[2]), dict(arms=[0, 0]), dict(arms=[0.0]),
    dict(arms=[]), dict(arms=None), dict(workers=True), dict(workers=2), dict(worker_arms=[[1]]),
    dict(worker_arms=[0]), dict(worker_arms=[[False]]), dict(outer_fold=None), dict(outer_fold=5),
    dict(outer_fold=True), dict(gpus=-1), dict(gpus=True), dict(gpus=2),
])
def test_malformed_tasks_keep_their_limit(previous, changes):
    plan, rows = previous
    reference = wall.history(plan, rows)
    assert wall.task_hours(plan, single(), reference) == 2
    plan["tasks"] = [single(**changes)]
    assert wall.apply_reference(plan, reference) == plan


@pytest.mark.parametrize("rate", [None, True, 0, -1, "100", float("nan"), float("inf"), 10**400])
def test_bad_rates_keep_the_limit(previous, rate):
    plan, rows = previous
    reference = wall.history(plan, rows)
    reference["rates"]["d"]["128"]["view"] = rate
    assert wall.task_hours(plan, single(), reference) == 12


def test_missing_reference_parts_keep_the_limit(previous):
    plan, rows = previous
    reference = wall.history(plan, rows)
    for bad in (None, [], {}, dict(reference, rates=[]), dict(reference, rates={"d": []}),
                dict(reference, rows=None), dict(reference, context=None)):
        assert wall.task_hours(plan, single(), bad) == 12


def test_device_and_revision_must_match(previous):
    plan, rows = previous
    plan["gpu"] = True
    reference = wall.history(plan, rows)
    legacy = {key: value for key, value in reference.items() if key != "gpu"}
    assert wall.task_hours(plan, single(), reference) == 2
    assert wall.task_hours(plan, single(), legacy) == 2
    assert wall.task_hours(plan, single(gpus=0), reference) == 12
    cpu = dict(plan, gpu=False)
    assert wall.task_hours(cpu, single(gpus=0), reference) == 12
    assert wall.task_hours(cpu, single(gpus=0), wall.history(cpu, rows)) == 2
    assert wall.task_hours(dict(plan, b5_revision=2), single(), reference) == 2
    assert wall.task_hours(dict(plan, b5_revision=3), single(), reference) == 12


def test_slowest_encoder_and_measured_small_budget_are_used(previous):
    plan, rows = previous
    plan["arms"][0]["encoder"] = "fast"
    plan["arms"].append(dict(plan["arms"][0], encoder="slow"))
    records = rows.to_dict("records")
    small = [record for record in records if record["training_size"] == 128]
    for record in small:
        record["encoder"] = "fast"
    records += [dict(record, encoder="slow", seconds=900., record_id=f"slow-{record['outer_fold']}")
                for record in small]
    reference = wall.history(plan, pd.DataFrame(records))
    assert reference["rates"]["d"] == {"128": {"view": 900.0}, "256": {"view": 300.0}}
    plan["arms"].append(dict(plan["arms"][0], training_size=32))
    assert wall.task_hours(plan, single(arms=[3]), reference) == 2
    reference["rates"]["d"]["32"] = {"view": 5000.0}
    assert wall.task_hours(plan, single(arms=[3]), reference) == 12
    reference["device_workers"]["d"]["32"] = {"view": 1}
    assert wall.task_hours(plan, single(arms=[3]), reference) == 4


@pytest.mark.parametrize("column,value", [
    ("source_commit", "other"), ("seconds", 0), ("seconds", float("nan")), ("seconds", float("inf")),
    ("train_rows", 32), ("test_rows", 99), ("outer_fold", 1), ("record_id", "0-1"), ("draw", 2),
])
def test_bad_history_is_refused(previous, column, value):
    plan, rows = previous
    rows.loc[0, column] = value
    with pytest.raises(ValueError):
        wall.history(plan, rows)


def test_whole_tier_preserves_indices_and_uses_its_longest_limit(previous, tmp_path):
    plan, rows = previous
    plan["gpu"] = True
    plan["tasks"] = [single(), single(arms=[1])]
    ref = wall.history(plan, rows)
    ref["rates"]["d"]["256"]["view"] = 7200.0
    file = tmp_path / "timing.json"
    file.write_text(json.dumps(ref))
    sha = hashlib.sha256(file.read_bytes()).hexdigest()
    before = deepcopy(plan)
    result = wall.retime_tier(plan, wall.load_reference(file, sha, plan))
    assert plan == before
    assert result.pop("walltime_reference") == {"sha256": sha, "source": ref["source"]}
    for task in result["tasks"]:
        assert task["resources"]["time_hours"] == 6
        task["resources"]["time_hours"] = 12
    assert result == before
    with pytest.raises(ValueError, match="SHA-256"):
        wall.load_reference(file, "0" * 64, plan)
    with pytest.raises(ValueError, match="Incompatible"):
        wall.load_reference(file, sha, dict(plan, gpu=False))
    with pytest.raises(ValueError, match="Incompatible"):
        wall.load_reference(file, sha, dict(plan, model="other"))
    plan["tasks"][1]["worker_arms"] = []
    assert wall.retime_tier(plan, wall.load_reference(file, sha, plan))["tasks"] == plan["tasks"]


def test_timing_cli_refuses_ambiguous_modes(monkeypatch, tmp_path):
    import sys

    from decisionlift.platform.vsc import benchmark_jobs

    args = ["plan", "--walltime-reference", str(tmp_path / "file.json"), "--phase", "B5", "--write"]
    for extra in ([], ["--walltime-sha256", "0" * 64, "--profile-fold"]):
        monkeypatch.setattr(sys, "argv", args + extra)
        with pytest.raises(SystemExit, match="2"):
            benchmark_jobs.main()


def test_changed_or_unknown_worker_density_keeps_native_limit(previous):
    plan, rows = previous
    plan["gpu"] = True
    task = single(arms=[0, 1], workers=2, worker_arms=[[0], [1]])
    assert wall.task_hours(plan, task, wall.history(plan, rows)) == 12
    assert wall.task_hours(plan, single(), wall.history(plan, rows.drop(columns="device_workers"))) == 12
    rows.loc[0, "device_workers"] = 2
    assert wall.task_hours(plan, single(), wall.history(plan, rows)) == 12
    rows["device_workers"] = 2
    assert wall.task_hours(plan, task, wall.history(plan, rows)) < 12
