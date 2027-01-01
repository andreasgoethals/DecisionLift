"""Cross-check the numerical comparisons embedded in the installed explorer."""

import shutil
import subprocess

import pytest

from decisionlift.reporting import site


@pytest.fixture
def run_js():
    node = shutil.which("node")
    if not node:
        pytest.skip("The interactive calculations require Node")

    # Run the same pure functions that ship to browsers, without a DOM.
    def code(start, end):
        return site.PAGE.split(start, 1)[1].split(end, 1)[0]

    source = (
        "const assert=require('node:assert/strict'); const finite=Number.isFinite;\n"
        "const learner=x=>x; const asText=x=>x;\n"
        "function rankColumn(" + code("function rankColumn(", "function toggleOrder(")
        + "function mean(" + code("function mean(", "function median(")
        + "function median(" + code("function median(", "function strip(")
        + "const distinct =" + code("const distinct =", "function option(")
        + "function gainBreakdown(" + code("function gainBreakdown(", "function complementSummary(")
        + "function matchedFieldEffects(" + code("function matchedFieldEffects(", "const fieldEffects=")
        + "function pairedBehaviour(" + code("function pairedBehaviour(", "function behaviourLink(")
        + "const embeddingName=" + code("const embeddingName=", "function inputComparison(")
        + "function matchedRanks(" + code("function matchedRanks(", "function rankPaths(")
        + "function deviceName(" + code("function deviceName(", "const hardware=")
        + "function comparisonRows(" + code("function comparisonRows(", "function answers(")
        + "function budgetSeries(" + code("function budgetSeries(", "function budgetChoices(")
    )

    def run(test):
        subprocess.run([node, "-"], input=source + test, text=True, encoding="utf-8", check=True, timeout=30)

    return run


def test_additional_gain_tracks_each_matching_embedding_and_all_tasks(run_js):
    run_js("""
const tasks=[{id:"a",task:"regression"},{id:"b",task:"regression"}];
const data=tasks.flatMap(({id},i)=>{
  const shared={dataset:id,metric:"r2",predictor:"p",evaluation:"B2",variant:"per_column/32",
                arm:"non_text_plus_frozen_e5",kind:"embedder"};
  return [{...shared,value:.5,component:"e5_small_v2"},{...shared,value:1,component:"e5_large_v2"},
    {...shared,arm:"non_text_plus_both_plus_frozen_e5",kind:"decision",component:"dm",
      variant:"encoder-e5_small_v2+per_column/32",value:i?.375:.875}];
});
const gains=rs=>incrementalGains(inputRows(rs,tasks,"p","dm","e5_large_v2",true),tasks);
assert.deepEqual(gains(data)[0].points.map(r=>r.gain),[.375,-.125]);
assert.equal(gains(data)[0].avg,.125);
assert.equal(gains(data.slice(1))[0].avg,null);
assert.equal(gains(data.concat(data[0]))[0].avg,null);
""")


def test_input_summary_keeps_model_and_metric_fixed_and_requires_every_task(run_js):
    run_js("""
const tasks=[{id:"a",task:"binary_classification"},{id:"b",task:"multiclass_classification"}];
const rows=tasks.flatMap(({id},i)=>{
  const shared={dataset:id,metric:i?"roc_auc_ovr_macro":"roc_auc",predictor:"p",kind:"decision",
                arm:"non_text_plus_both",evaluation:"B1"};
  return [{...shared,value:i?.625:.875,component:"d"},{...shared,value:1,component:"other"},
      {...shared,value:.5,kind:"native",evaluation:"B4",arm:"original_features",component:"n",predictor:"n"},
      {...shared,value:.8,kind:"embedder",evaluation:"B2",arm:"non_text_plus_frozen_e5",
       component:"e5_small_v2",variant:"joint/64"}];
});
const compare=rs=>inputRows(rs,tasks,"p","d","e5_small_v2",false);
assert.deepEqual(compare(rows).map(r=>[r.group,r.score]),[["answer",.75],["native",.5]]);
assert.equal(compare(rows.slice(1))[0].score,null);
assert.equal(compare(rows.concat(rows[0]))[0].score,null);
rows[0].metric="r2";
assert.equal(compare(rows)[0].score,null);
""")


def test_matching_targets_prevents_silent_changes_of_rank_and_coverage(run_js):
    run_js("""
const ids=["x","y"],preds=["left","right"];
const pairs=ids.flatMap((component,i)=>preds.map((predictor,j)=>({
  component,predictor,dataset:"both",gain:i===j?.1:.2})));
pairs.push({component:"x",predictor:"left",dataset:"partial",gain:100});
const run=rows=>matchedRanks(rows,ids,preds,1);
assert.deepEqual(run(pairs).map(r=>r.places),[[2,1],[1,2]]);
assert.deepEqual(run(pairs.slice(1)),[]);
assert.deepEqual(run(pairs.concat(pairs[0])),[]);
assert.deepEqual(matchedRanks(pairs,ids,preds,2),[]);
const cells=[{measure:"auc",component:"x",dataset:"a",value:.6},
             {measure:"auc",component:"x",dataset:"b",value:.8},
             {measure:"ece",component:"x",dataset:"a",value:.1}];
assert.deepEqual(pairedBehaviour(cells,ids,"auc","ece"),[{id:"x",x:.6,y:.1,tasks:1}]);
""")


def test_default_predictor_uses_baseline_ranks_only(run_js):
    run_js("""
const p=["first","second"];
const rows=[{arm:"non_text",dataset:"task",predictor:p[0],value:.5},
            {arm:"non_text",dataset:"task",predictor:p[1],value:.8},
            {arm:"non_text_plus_both",dataset:"task",predictor:p[0],value:1}];
assert.equal(preferredBaseline(rows,["task"],p),"second");
assert.equal(preferredBaseline(rows,["task","extra"],p),"first");
""")

def test_field_panel_pairs_before_median_and_rejects_missing_or_tied_winners(run_js):
    run_js("""
const sets=[{id:"retired"},{id:"d",fields:["foo","bar"],task:"regression"}];
const providers=["a","b","c"];
const full=providers.map((component,i)=>({
    dataset:"d",predictor:"p",kind:"decision",component,arm:"non_text_plus_per_column",
    evaluation:"B1",metric:"r2",value:[.125,.75,.875][i],status:"ok"}));
const omit=full.flatMap((r,i)=>[0,1].map(j=>({...r,arm:"non_text_plus_per_column_without_one_text",evaluation:"B6",
    value:j?r.value-.125:[0,0,.8125][i],variant:"without_text_"+j})));
const sample=[...full,...omit];
const effects=rs=>matchedFieldEffects(rs,sets,["p"],providers);
const rows=effects(sample);
assert.deepEqual(rows.map(r=>r.effect),[.125,.125]);
assert(!leadingFields(rows,["p"]).consistent);
assert(leadingFields([{...rows[0],effect:.25},rows[1]],["p"]).consistent);
assert(!leadingFields([{...rows[0],effect:-.1}],["p"]).consistent);
assert.deepEqual(effects(sample.slice(1)),[]);
assert.deepEqual(effects(sample.concat(omit[0])),[]);
assert.deepEqual(effects(sample.concat(full[0])),[]);
assert.deepEqual(effects(sample.slice(0,-1).concat({...omit.at(-1),metric:"roc_auc"})),[]);
assert.deepEqual(effects(sample.slice(0,-1).concat({...omit.at(-1),status:"missing"})),[]);
""")


def test_findings_separate_units_and_give_each_dataset_one_vote(run_js):
    run_js("""
const changes = gainBreakdown([{dataset:"x",metric:"roc_auc",change:.25},
  {dataset:"x",metric:"roc_auc",change:0},{dataset:"y",metric:"roc_auc_ovr_macro",change:.5},
  {dataset:"z",metric:"r2",change:-.125}]);
assert.deepEqual(changes,{n:4,higher:2,lower:1,tied:1,auc:.3125,r2:-.125});
const close=gainBreakdown([.001,-.001].map(change=>({dataset:"r",change,metric:"r2"})));
assert.equal(close.tied,2);
assert.equal(close.auc,null);
assert.equal(close.r2,0);
""")


def test_native_additions_match_the_same_native_system_tasks_and_decision_model(run_js):
    run_js("""
const tasks=[{id:"a",task:"regression"},{id:"b",task:"regression"}];
const rows=tasks.flatMap(({id})=>{
  const shared={evaluation:"B4",predictor:"p",dataset:id,metric:"r2",status:"ok"};
  const more={...shared,arm:"original_features_plus_both",kind:"decision",component:"model",value:.625};
  return [{...shared,arm:"original_features",kind:"native",component:"p",value:.5},
    more,{...more,predictor:"other",value:.875},{...more,component:"other",value:.25}];
});
const pair=rs=>nativePairs(rs,tasks,"model")[0];
assert.equal(pair(rows).change,.125);
assert.equal(pair(rows.slice(1)).change,null);
assert.equal(pair(rows.concat(rows[1])).change,null);
assert.equal(pair(rows.filter((r,i)=>i!==1)).matched,1);
assert.deepEqual(inputRows(rows,tasks,"p","model","x",true).map(r=>r.score),[.5]);
""")


def test_label_budget_holds_the_panel_fixed_and_retains_extreme_losses(run_js):
    run_js("""
const data=[128,256].flatMap(training_size=>["x","y","z"].flatMap(dataset=>{
  const shared={dataset,predictor:"p",training_size,draws:5,baseline:.4,metric:"r2"};
  return [{...shared,arm:"non_text_plus_both",component:"a",gain:.125},
    {...shared,arm:"non_text_plus_both",component:"b",gain:.375},
    {...shared,arm:"non_text_plus_supervised_probe",component:"e5_small_v2",gain:.2},
    {...shared,arm:"non_text_plus_frozen_e5",component:"e",gain:dataset==="z"?-1e26:.05}];
}));
const series=(rs,stat="median")=>budgetSeries(rs,["x","y","z"],["p"],["a","b"],[128,256],"","e",stat);
assert.equal(series(data)[0].answers,.25);
const paired=rows=>budgetSeries(rows,["x","y","z"],["p"],["a","b"],[128,256],"","e","mean",true);
assert.deepEqual(paired(data),[]);
const medians=data.filter(d=>d.component==="a").map(d=>({...d,arm:"median_per_draw",component:"reference",gain:.375}));
assert.equal(paired([...data,...medians])[0].answers,.375);
assert.deepEqual(paired([...data,...medians.slice(1)]),[]);
assert(Math.abs(paired([...data,...medians])[0].vs_probe-(.375-.2)) < Number.EPSILON);
assert.equal(series(data)[0].frozen,.05);
assert.equal(series(data)[0].low.value,-1e26);
assert(series(data,"mean")[0].frozen< -1e25);
assert.deepEqual(series(data.slice(1)),[]);
assert.deepEqual(series(data.concat(data[1])),[]);
data[0].draws=4;
assert.deepEqual(series(data),[]);
""")


def test_same_model_counts_keep_strict_signs_and_do_not_pool_metrics(run_js):
    run_js("""
const rows = [
  {unit:"AUC",margin:.01,comparisons:4,worse_alone_but_helps:1},
  {unit:"R²",margin:0,comparisons:3,worse_alone_but_helps:2},
  {unit:"AUC",margin:0,comparisons:4,worse_alone_but_helps:3},
  {unit:"AUC",margin:0,comparisons:2,worse_alone_but_helps:0}
];
assert.deepEqual(fixedSignCounts(rows),[
  {unit:"AUC",margin:0,opposite:3,n:6},
  {unit:"AUC",margin:.01,opposite:1,n:4},
  {unit:"R²",margin:0,opposite:2,n:3}
]);
assert.deepEqual(fixedSignCounts([]),[]);
""")


def test_landing_view_switches_the_score_and_export_together_and_limits_the_claim(run_js):
    run_js("""
const cells=["B1","B2","B3"].map((evaluation,i)=>({
  dataset:"r",predictor:"p",metric:"r2",evaluation,baseline:.25,models:3,
  median_score:.75-.125*i,change:.5-.125*i,mean_score:-2,mean_change:-2.25
}));
const typical=selectedComplements(cells,"median");
const average=selectedComplements(cells,"mean");
assert.equal(mean(typical.map(r=>r.change)),.375);
assert.equal(average[0].augmented,-2);
assert.equal(average[0].change,-2.25);
assert.equal(average[0].aggregate,"mean");
assert.equal("median_score" in average[0],false);
assert.equal("mean_score" in typical[0],false);
assert.equal(cells[0].change,.5);
assert.equal(replaceOrAdd(typical,"B2")[0].replace,.5);
assert.equal(replaceOrAdd(typical,"B2")[0].add,.375);
assert.deepEqual(replaceOrAdd(typical.map((r,i)=>i===1?{...r,predictor:"q"}:r),"B2"),[]);
const alternative=typical.map((r,i)=>i===2?{...r,baseline:.875,augmented:.94,change:.065}:r);
assert.equal(replaceOrAdd(alternative)[0].replace,-.125);
assert.equal(replaceOrAdd(alternative)[0].add,.065);
const coupled=[...alternative,...typical.map(r=>({...r,predictor:"q"}))];
assert.equal(replaceOrAdd(coupled)[0].replace,.1875);
assert.equal(replaceOrAdd(coupled)[0].add,.1575);
assert.deepEqual(replaceOrAdd(coupled.slice(1)),[]);
assert.deepEqual(replaceOrAdd([...alternative,alternative[0]]),[]);
assert.deepEqual(replaceOrAdd(typical.map((r,i)=>i===2?{...r,models:1}:r)),[]);
assert.deepEqual(replaceOrAdd(typical.map((r,i)=>i===2?{...r,baseline:null}:r)),[]);
assert.deepEqual(replaceOrAdd(typical.slice(0,2)),[]);
assert.equal(selectedComplements([{...cells[0],mean_score:null}],"mean")[0].aggregate,"median");
""")


def test_partial_evidence_and_unrecorded_hardware_do_not_become_ranked_results(run_js):
    run_js("""
const models=["m"];
const D={dataset_count:2,answer_reporting:{geometry:["e","f"]},behaviour:[
    {component:"m",axis:"validity",status:"partial",value:null,observed_value:.88,datasets:1,expected_datasets:2}
]};
const row=measureRows("validity","",false)[0];
assert.equal(row.value,null);
assert.equal(row.observed,.88);
assert.equal(row.n,1);
assert.deepEqual(measureRows("stability","",false),[]);
const geometry=[{cells:[["m","x",.25],["m","y",.5]]}];
assert.equal(measureRows("a3_similarity","",false)[0].value,null);
geometry.push({cells:[["m","x",.75]]});
const partial=measureRows("a3_similarity","",false)[0];
assert.equal(partial.value,null);
assert.equal(partial.n,1);
assert.equal(measureRows("a3_similarity","x",false)[0].value,.5);
assert.equal(measureRows("a3_similarity","y",false)[0].value,null);
for(const value of [null,"","  unknown ","unrecorded","A100, B200"])assert.equal(deviceName(value),"");
assert.equal(deviceName(" b200 "),"B200");
""")
