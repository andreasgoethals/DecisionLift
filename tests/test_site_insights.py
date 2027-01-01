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


def test_price_reference_is_the_median_of_the_displayed_rates():
    rates = site.PAGE.split("const b200Reference=", 1)[1].split("function marketNote(", 1)[0]
    median = site.PAGE.split("function median(values)", 1)[1].split("function strip(", 1)[0]
    result = _javascript("const finite=Number.isFinite;function median(values)" + median +
                         "const b200Reference=" + rates + """
const current=referenceRate();
b200Reference.offers=[["a",3],["b",11],["c",7],["d",5]];
console.log(JSON.stringify([current, referenceRate()]));
""")
    assert result == [8.50, 6]


def test_frontier_respects_release_cost_and_hardware():
    render = site.PAGE.split("function costScores(", 1)[1].split("function frontier()", 1)[0]
    result = _javascript("""
const D={cost_metric:'elapsed',cost:[{kind:'decision',hardware:'h100',component:'x',elapsed:2}]};
const finite=Number.isFinite,baseOrder=['x'],val=()=>.4,hardware=['H100'],frontierDevices=()=>hardware;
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


def _run_page_startup(body):
    """Run the shipped initializers in their published order, before the first navigation."""
    init = site.PAGE.split("function mountReport(D) {", 1)[1].split("const pages=", 1)[0]
    return _javascript("""
class Node {
  constructor() {
    this.children=[]; this.value=""; this.parentElement={};
    this.style={setProperty(){}};this.dataset={};
  }
  setAttribute(){}
  getBoundingClientRect(){return {width:420}}
  appendChild(x){this.children.push(x)}
  replaceChildren(){this.children=[]}
  get options(){return this.children}
}
const nodes={}, get=id=>nodes[id]??=new Node();
const document={documentElement:new Node(),getElementById:get,createElement:()=>new Node(),createElementNS:()=>new Node()};
const matchMedia=()=>({matches:false});
function start(D){
""" + init + """
  return {drawProfile,scoreKeys,models,ranking,costScores,frontierDevices,tailMessage,ranked,fixedModels};
}
const base={suite:"test",snapshot:"abc",datasets:[{id:"b",name:"B"},{id:"a",name:"A"}],labels:{},
  leaderboard:[],behaviour:[],cost:[],models:[],paired_gains:[],headline:{},predictor_labels:{}};
""" + body)


def test_pinned_downloads_start_after_the_dataset_catalogue():
    out = _run_page_startup("""
start(base);
const empty=get('files-data').children.length;
start({...base,hub:"lab/bench",dataset_revision:"a".repeat(40),
       downloads:{"features/m/b/joint.zip":"b".repeat(64),"prepared/a/data.parquet":"c".repeat(64)}});
console.log(JSON.stringify([empty,get("files-data").children.map(x=>[x.value,x.textContent])]));
""")
    assert out == [0, [["a", "A"], ["b", "B"]]]


def test_unranked_utility_is_explained_without_leaking_a_rank():
    out = _run_page_startup("""
const reports=[];
const texts=node=>[node.textContent,...node.children.flatMap(texts)].filter(Boolean);
for(const [score_review,n] of [["pending_review",2],["partial",1],["gate_not_passed",2]]){
  const r={component:"b",score_review,datasets:n,eligible_datasets:2,utility:null,
    observed_utility:score_review==="pending_review"?.25:null};
  const page=start({...base,labels:{a:"A",b:"B"},leaderboard:[{component:"a",utility:.5},r]});
  get("profile-model").value="b";get("profile-body").replaceChildren();
  page.drawProfile();reports.push(texts(get("profile-body")).join(" "));
}
console.log(JSON.stringify(reports));
""")
    assert all("unranked" in line and " · rank " not in line and "No measurement" not in line for line in out)
    assert "25.0%" in out[0] and "review" in out[0]
    assert "1 of 2" in out[1] and "gate" in out[2]


def test_frontier_hardware_and_tail_warning_follow_the_plotted_cohort():
    out = _run_page_startup("""
const cost_metric="gpu_seconds_per_1000_requests";
const cost=["B200","H100"].map((hardware,i)=>({kind:"decision",component:["a","b"][i],hardware,[cost_metric]:i+1}));
const models=["a","b"].map(component=>({component,kind:"decision",revision:"v1"}));
const leaderboard=[{component:"a",utility:.1},{component:"b",utility:null}];
const page=start({...base,models,cost_metric,cost,leaderboard,labels:{a:"Shown",b:"Outside"},
  datasets:[{id:"r",name:"R",task:"regression"}],answer_reporting:{reference:{a:"v1"}}});
const values=["a","b"].map((component,i)=>({component,dataset:"r",predictor:"p",score:-1-i,raw_gain:-1-i}));
const notes=[page.ranked,page.fixedModels].map(list=>{
  const box=new Node(); page.tailMessage(box,values,list);
  return box.children.map(t=>t.textContent).join(" ");
});
console.log(JSON.stringify([page.frontierDevices("utility"),page.costScores("utility").map(r=>r.id),notes]));
""")
    assert out[:2] == [["B200"], ["a"]]
    assert all("Shown" in note and "Outside" not in note for note in out[2])


def test_cross_hardware_time_is_not_a_leaderboard_axis():
    out = _run_page_startup("""
function available(devices) {
  const cost_metric="gpu_seconds_per_1000_requests";
  const cost=devices.map((hardware,i)=>({kind:"decision",component:["a","b"][i],hardware,[cost_metric]:i+1}));
  return start({...base,labels:{a:"A",b:"B"},cost_metric,cost}).scoreKeys.includes("cost");
}
console.log(JSON.stringify([available(["B200","H100"]),available(["B200",null]),available(["b200","B200"]),
  available(["unknown"," UNKNOWN"]),available(["unrecorded","UNRECORDED"]),available(["B200,H100","B200,H100"])]));
""")
    assert out == [False, False, True, False, False, False]


@pytest.mark.parametrize("devices", [["B200", "H100"], ["B200", None], ["B200, H100"] * 2, ["Unrecorded"] * 2])
def test_offline_figures_avoid_mixed_hardware_rankings(devices):
    import matplotlib.pyplot as plt
    import pandas as pd

    from decisionlift.reporting import benchmark

    metric = "gpu_seconds_per_1000_requests"
    panel = pd.DataFrame({"component": ["a", "b"], "hardware": devices, "utility": [.2, .4],
                          "ci_low": [.1, .2], "ci_high": [.3, .7], metric: [3., 1.]})
    assert benchmark.efficiency_figure(panel, {}, metric) is None
    fig, _, caption = benchmark.leaderboard_figure(panel, {}, "confirmed", metric=metric)
    assert len(fig.axes) == 1 and "hardware" in caption
    plt.close(fig)
    fig, _, caption = benchmark.cost_figure(panel, {}, metric)
    assert "within" in caption
    assert all("B200" in t.get_text() or "H100" in t.get_text() or "unrecorded" in t.get_text()
               for t in fig.axes[0].get_yticklabels())
    plt.close(fig)
