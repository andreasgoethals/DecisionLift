"""Publication contracts of the offline explorer, exercised without network or model access."""
import json
import shutil
import subprocess

import pytest

from decisionlift import cli
from decisionlift.reporting import site
from decisionlift.results import fetch, summaries


def _javascript(source):
    node = shutil.which("node")
    if not node:
        pytest.skip("Rendering interactive views requires JavaScript")
    result = subprocess.run([node, "-"], input=source, text=True, capture_output=True,
                            encoding="utf-8", timeout=15, check=True)
    return json.loads(result.stdout)


def test_frontier_respects_release_cost_and_hardware():
    render = site.PAGE.split("function costScores(", 1)[1].split("function frontier()", 1)[0]
    result = _javascript("""
const D={cost_metric:'elapsed',cost:[{kind:'decision',hardware:'h100',component:'x',elapsed:2}]};
const finite=Number.isFinite,baseOrder=['x'],val=()=>.4,hardware=['H100'];
let gpuTime=false;
function costScores(""" + render + """
const raw=costScores("utility"), denied=costScores("utility",true,8);
gpuTime=true;
D.cost_metric="gpu_seconds_per_1000_requests";
D.cost[0][D.cost_metric]=3600;
const other=costScores("utility",true,8);
hardware[0]="B200"; D.cost[0].hardware="B200";
const priced=costScores("utility",true,8);
hardware.push("H100");
console.log(JSON.stringify([raw[0].x,denied,other,priced[0].x,costScores("utility")]));
""")
    assert result == [2, [], [], 8, []]


def test_relative_view_uses_unchanged_reviewed_panels_and_handles_degenerate_ranges():
    code = site.PAGE[site.PAGE.index("function relativeGains("):].split("const ranked=", 1)[0]
    output = _javascript("const finite=Number.isFinite;\n" + code + """
function run(values, opts={}) {
  const rows=values.map((v,i)=>({component:"abcx"[i],dataset:"d",predictor:"p",raw_gain:v,
    gain:opts.ceiling?null:v*5, baseline:opts.ceiling?.99:opts.mismatch&&i===0?.81:.80}));
  if(opts.duplicate)rows[1].component="a";
  if(opts.mixed)rows[1].predictor="q";
  const result=relativeGains(rows,["a","b","c"]);
  if(rows.some(r=>"relative" in r))throw Error("Changed input");
  return result.map(r=>r.relative);
}
console.log(JSON.stringify([run([-3,-2,-1,50]),run([1,1,1]),run([1,2]),run([1,2,3],{ceiling:true}),
  run([1,2,3],{mismatch:true}),run([1,2,3],{duplicate:true}),run([1,2,3],{mixed:true})]));
""")
    assert output[0] == [0, .5, 1, None]
    assert all(value is None for sample in output[1:] for value in sample)


def test_swap_view_keeps_inconclusive_requests_separate_from_inapplicable_tasks():
    code = site.PAGE[site.PAGE.index("const panels ="):].split("const panelArm", 1)[0]
    values = _javascript("""
const D={panels:[{evaluation:"A2",arm:"meaning_swap",variant:"all_requests",
  metric:"meaning_following_rate", cells:[["a","x",0]]}], a2_checks:[
  {dataset:"x",component:"a",measured:5,informative_requests:2},
  {dataset:"y",component:"a",measured:5,informative_requests:0},
  {dataset:"z",component:"a",measured:null,informative_requests:null}]};
""" + code + "\nconsole.log(JSON.stringify(swapPanel.cells))")
    assert values == [["a", "x", 0], ["a", "y", None]]


def test_site_from_an_immutable_dataset_uses_only_the_downloaded_summaries(tmp_path, monkeypatch):
    rev, destination = "c" * 40, tmp_path / "space"
    seen = []

    def download(suite, root, *, revision, snapshot):
        assert snapshot.keywords["downloads"] == {}
        assert revision == rev and not list(root.iterdir())
        seen.append((suite.name, root))

    def load(name, root):
        assert seen == [(name, root)]
        return {"source": "pinned"}

    monkeypatch.setattr(fetch, "fetch_summaries", download)
    monkeypatch.setattr(summaries, "load", load)
    monkeypatch.setattr(site, "build", lambda tables, out, *, hub: seen.append((tables, out, hub)))
    args = ["report", "--site", str(destination), "--dataset-revision"]
    with pytest.raises(SystemExit, match="full lowercase"):
        cli.main([*args, "main"])
    with pytest.raises(SystemExit, match="--site"):
        cli.main(["report", "--dataset-revision", rev])
    assert cli.main([*args, rev]) == 0
    assert not seen[0][1].exists()
    assert seen[1][:2] == ({"source": "pinned"}, destination)
    assert seen[1][2]["dataset_revision"] == rev
    assert seen[1][2]["dataset"]

def test_ranks_use_full_unrounded_columns_and_leave_incomplete_scores_blank():
    code = site.PAGE[site.PAGE.index("function rankColumn("):].split("function toggleOrder(", 1)[0]
    values = _javascript(code + """
const input=[["a",.8],["b",.8001],["c",null],["d",.8],["e",.6]];
console.log(JSON.stringify([true,false].map(direction=>Object.fromEntries(rankColumn(input,direction)))));
""")
    assert values == [{"a": 2, "b": 4, "d": 2, "e": 1}, {"a": 2, "b": 1, "d": 2, "e": 4}]


def test_gain_breakdown_omits_missing_pairs():
    code = site.PAGE.split("function gainBreakdown(", 1)[1].split("function complementSummary(", 1)[0]
    result = _javascript("""
const finite=Number.isFinite, distinct=x=>[...new Set(x)], mean=x=>x.length?x.reduce((a,b)=>a+b)/x.length:null;
function gainBreakdown(""" + code + """
console.log(JSON.stringify(gainBreakdown([.02,null,NaN].map(change=>({change,metric:'auc',dataset:'a'})))));
""")
    assert result == dict(higher=1, lower=0, tied=0, auc=.02, r2=None, n=1)


def test_public_selector_excludes_registration_and_gate_only_rows():
    import pandas as pd

    tables = {name: pd.DataFrame() for name in site.DOWNLOADS}
    tables.update(
        _sources={"suite": "offline", "suite_version": "1", "records": 2, "headline": {}},
        leaderboard=pd.DataFrame({"component": ["tested"]}),
        behaviour=pd.DataFrame({"component": ["candidate", "partial"], "status": ["missing", "partial"]}),
        models=pd.DataFrame({"component": ["candidate", "tested", "partial", "reference"],
                             "kind": ["decision", "decision", "decision", "predictor"]}),
    )
    for key in ("metric_intervals", "site_per_dataset"):
        tables[key] = pd.DataFrame({"component": ["candidate", "partial", "reference"]})
    cleaned, _ = site._measured_tables(tables)
    for key in ("metric_intervals", "site_per_dataset"):
        assert list(cleaned[key].component) == ["partial", "reference"]
    public = site.payload(tables, {"candidate": "Unused"})
    assert set(public["labels"]) == {"tested", "partial"}
    assert [row["component"] for row in public["behaviour"]] == ["partial"]
    assert {row["component"] for row in public["models"]} == {"tested", "partial", "reference"}
    assert len(tables["models"]) == 4  # Internal qualification records are preserved.
