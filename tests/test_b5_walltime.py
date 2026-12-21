"""Only coherent B5 timing history may shorten an allocation."""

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
                    provider=None, record_id=f"{i}-{j}", test_rows=100, outer_fold=j,
                    train_rows=arm["training_size"], seconds=100. + 200*i)
               for i, arm in enumerate(plan["arms"]) for j in range(5)]
    return plan, pd.DataFrame(records)


def test_same_worker_loads_and_array_indices(previous):
    plan, rows = previous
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


@pytest.mark.parametrize("column,value", [
    ("source_commit", "other"), ("seconds", 0), ("seconds", float("nan")), ("seconds", float("inf")),
    ("train_rows", 32), ("test_rows", 99), ("outer_fold", 1), ("record_id", "0-1"), ("draw", 2),
])
def test_bad_history_is_refused(previous, column, value):
    plan, rows = previous
    rows.loc[0, column] = value
    with pytest.raises(ValueError):
        wall.history(plan, rows)
