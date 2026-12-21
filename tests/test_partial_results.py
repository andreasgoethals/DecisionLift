"""Failed cells, partial panels and absent intervals must stay distinguishable from zeros."""
import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from decisionlift.evaluations.common import features, predictions
from decisionlift.reporting import site
from decisionlift.results import metrics, schema, store, summaries


def test_failed_measurements_stay_unranked_but_retain_incurred_cost():
    axis = dict(evaluation="A2", arm="a", metric="score")
    config = {"axes": {"metric": axis}}
    data = pd.DataFrame([dict(**axis, kind="decision", component="x", dataset=d, variant=None, value=v, status=s)
                         for d, v, s in (("p", .1, "ok"), ("q", .8, "error"), ("r", .4, "skipped"))])
    panel = summaries.behaviour_table(data, config, ["x"], dataset_types=dict.fromkeys("pqr", "regression"))
    assert panel.status.item() == "partial" and panel.value.isna().all()
    assert panel.observed_value.item() == pytest.approx(.1)
    gains = pd.DataFrame([dict(component="x", dataset="p", predictor="weak", gain=.1)])
    rows = summaries.site_per_dataset(data, gains, [], config)
    assert list(rows[["dataset", "measure"]].itertuples(index=False, name=None)) == [("p", "metric")]

    record = SimpleNamespace(evaluation="A1", dataset=schema.DatasetRef(store.ALL_DATASETS, "v"),
                             component=schema.Component("decision", "x", "v"), cost=schema.Cost(gpu_seconds=12),
                             configurations=[schema.Configuration("compute", None, None, "error", {"rate": 3},
                                                                 ci={"rate": {"lower": 2, "upper": 4}})])
    cost = summaries.cost_table([record], dict(evaluation="A1", arm="compute", metrics=["rate"]))
    assert cost.rate.isna().all() and cost.gpu_seconds.item() == 12
    assert summaries.interval_table([record]).empty


def test_paired_differences_respect_each_panels_interval_level():
    axis = dict(evaluation="A2", arm="a", metric="score")
    config = {"axes": {"metric": axis}, "interval": dict(level=.60), "headline_interval": dict(level=.80)}
    data = pd.DataFrame([dict(**axis, kind="decision", component=m, dataset=str(i), variant=None,
                              value=i if m == "x" else 0, status="ok") for m in "xy" for i in range(10)])
    panel = summaries.behaviour_table(data, config, ["x", "y"], dataset_types=dict.fromkeys("0123456789", "regression"))
    gains = data.assign(predictor="p", gain=data.value)
    pairs = summaries.model_differences(data, gains, ["p"], config, panel, ["x", "y"]).set_index("measure")
    for measure, level in (("metric", .60), ("utility", .80)):
        expected = metrics.bootstrap_interval(np.arange(10), resamples=2000, seed=0, level=level)
        assert tuple(pairs.loc[measure, ["ci_low", "ci_high"]]) == pytest.approx(expected)


def test_comparison_includes_models_with_only_partial_observations():
    node = shutil.which("node")
    if not node:
        pytest.skip("Rendering this static site's comparison requires JavaScript")
    # Exercise the same projection used for the behaviour table, including an
    # observed zero. Partial means must never sneak into the rank column.
    projection = site.PAGE[site.PAGE.index("function comparisonRows("):].split("function measureRows(", 1)[0]
    ranks = site.PAGE[site.PAGE.index("function rankColumn("):].split("function toggleOrder(", 1)[0]
    script = projection + ranks + """
const rows=comparisonRows(["partial","zero","absent","complete"],"validity",[
  {component:"partial",axis:"validity",status:"partial",observed_value:.5,value:null,datasets:1,expected_datasets:2},
  {component:"zero",axis:"validity",status:"partial",observed_value:0,value:null,datasets:1,expected_datasets:2},
  {component:"complete",axis:"validity",status:"measured",value:.6,datasets:2,expected_datasets:2}]);
const places=rankColumn(rows.map(r=>[r.id,r.value]),false);
console.log(JSON.stringify(rows.map(r=>[r.id,r.observed,r.n+"/"+r.total,places.get(r.id)])));
"""
    result = subprocess.run([node, "-"], input=script, capture_output=True, encoding="utf-8", timeout=15, check=True)
    assert json.loads(result.stdout) == [
        ["partial", .5, "1/2", None], ["zero", 0, "1/2", None], ["complete", None, "2/2", 1],
    ]


def test_profile_reverses_real_intervals_and_preserves_missing_ones():
    node = shutil.which("node")
    if not node:
        pytest.skip("Rendering this static site's profile requires JavaScript")
    renderer = site.PAGE[site.PAGE.index("function drawProfile()"):].split("// --", 1)[0]
    script = """
const MEASURES = {}, document = {getElementById: () => ({value:"b"})}, fmt = String;
const D = {models: [], confidence_levels:{utility:.8}, model_differences: [
  {component_a:"a", component_b:"b", measure:"utility", difference:null, ci_low:null, ci_high:null},
  {component_a:"a", component_b:"b", measure:"utility", difference:1, ci_low:-2, ci_high:3}]};
function profileDifferences(parent, rows) {
  console.log(JSON.stringify(rows.map(r => [r.difference, r.low, r.high, r.interval])));
}
"""
    out = subprocess.run([node, "-"], input=script + renderer + "\ndrawProfile();", encoding="utf-8",
                         capture_output=True, timeout=15, check=True)
    assert json.loads(out.stdout) == [[None, None, None, "–"], [-1, -3, 2, "80% [-3, 2]"]]


def test_export_scalar_mismatches_survive_optimized_python():
    code = """
from decisionlift.evaluations.A.score_exports import assert_equal
checks = []
for value in [2, float('nan'), 1]:
    assert_equal('score', value, 1, checks)
print([c['equal'] for c in checks])
"""
    out = subprocess.run([sys.executable, "-B", "-O", "-c", code], capture_output=True,
                         text=True, timeout=60, check=True)
    assert out.stdout.strip() == "[False, False, True]"


def test_only_explicitly_augmented_native_sets_use_the_decision_block(monkeypatch):
    monkeypatch.setattr(features, "EMBEDDING_FEATURE_SETS", (*features.EMBEDDING_FEATURE_SETS, "another_embedding"))
    monkeypatch.setattr(features, "NATIVE_FEATURE_SETS", (*features.NATIVE_FEATURE_SETS, "another_native"))
    for name in (*features.EMBEDDING_FEATURE_SETS, *features.NATIVE_FEATURE_SETS):
        expected = "non_text_plus_both" if name == features.NATIVE_PLUS_DECISION else "non_text"
        assert features.decision_feature_set(name) == expected
    assert features.decision_feature_set(features.DECISION_PLUS_EMBEDDING) == "non_text_plus_both"


def test_failed_prediction_store_initialisation_closes_the_database(tmp_path, monkeypatch):
    db = predictions.sqlite3.connect(":memory:")
    db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("INSERT INTO metadata VALUES ('schema','unsupported')")
    db.commit()
    monkeypatch.setattr(predictions.sqlite3, "connect", lambda *args, **kwargs: db)
    with pytest.raises(ValueError, match="Unknown evaluation database schema"), predictions.connect(tmp_path / "store"):
        pytest.fail("The schema check should reject this database")
    with pytest.raises(predictions.sqlite3.ProgrammingError, match="closed"):
        db.execute("SELECT 1")
