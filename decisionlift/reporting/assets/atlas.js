// The overview consumes only complete, released metrics. For a test, show the individual
// observations instead of manufacturing an aggregate from the visible subset.
const METRIC_GUIDES={
  rows:"Source rows used in this measurement. Identical texts can share a request.",
  unique_inputs:"Distinct requests evaluated after deduplication. Repeated inputs count once.",
  text_groups:"Number of text groups represented in this comparison.",
  binary_p_positive:"Median probability assigned to the positive class. Compare with the observed prevalence to put it in context.",
  regression_level:"Median expected level on the nine-point scale, from −4 to +4. This is an ordering of evidence, not a prediction in target units.",
  regression_spread:"Mean within-answer standard deviation across the nine ordered levels. Larger values mean a wider spread of probability.",
  classification_auc:"Joint answers scored directly against the labels. Binary tasks use ROC AUC. Multiclass tasks average one-vs-rest AUC over classes. Chance ordering gives 0.5.",
  regression_spearman:"Rank correlation between the expected answer level and the observed target. A value of 1 means perfect agreement in order. Estimating R² requires predictions in target units.",
  roc_auc:"Binary ROC AUC. How often does a positive example outrank a negative one? Ties count half.",
  roc_auc_ovr_macro:"Multiclass ROC AUC, with each class compared against all others and weighted equally.",
  spearman_expected_level:"Correlation of the ranks of expected level and observed outcome. The nine levels indicate ordering, not target units.",
  brier:"Mean squared error of the probability forecast against the observed outcome. Compare within a task. Lower is better.",
  log_loss:"Average negative log probability assigned to the true class. Confident errors incur a larger penalty.",
  overconfidence:"Mean top probability minus observed accuracy. A positive gap indicates overconfidence.",
  ece:"Expected calibration error. Within each confidence bin compare accuracy with confidence, then weight absolute gaps by bin size. Smaller is better.",
  mean_predicted:"Average predicted probability of the positive outcome.",
  observed_rate:"Share of rows with the positive outcome, for comparison with the average forecast.",
  calibration_in_the_large:"Signed gap between the average probability assigned to the positive class and the observed rate.",
  class_mix_tv:"Probability mass that must move to match the observed class proportions, from 0 to 1.",
  first_listed_bias:"Average probability of the first option minus its observed frequency. Positive means the model assigns it more mass.",
  first_listed_observed:"Observed frequency of the class listed first.",
  first_listed_mass:"Average probability assigned to the first option.",
  consensus_agreement:"How often the most likely answer matches the consensus of the other models in the frozen cohort. Agreement does not establish accuracy.",
  coherence_inputs:"Number of inputs with enough information to compare separate and joint answers.",
  mean_absolute_difference:"Mean absolute gap between the joint score and the average of the single-field scores.",
  mean_signed_difference:"Joint score minus the average of the single-field scores. Opposite changes can cancel.",
  mean_tv_joint_vs_columns:"Average probability mass moved between the joint answer and the mean of the single-field answers.",
  normalized_entropy_joint_minus_per_column:"Mean normalised entropy of joint answers minus the per-field value. Negative values indicate more concentrated joint answers.",
  spearman_joint_vs_columns:"Rank correlation of joint scores with the average single-field scores.",
  median_length:"Joint inputs use the median request length in characters. The per-column view gives each field equal weight and averages the field medians.",
  spearman_length_confidence:"Rank correlation of input length with model confidence. This association need not be causal.",
  spearman_length_scalar:"Rank correlation of text length with the model’s scalar answer score.",
  informative_requests:"Requests whose unchanged answer differs enough from its reversal to measure meaning-following.",
  informative_rate:"Proportion of measured requests where the original and its reversal differ by at least 0.10 in total variation.",
  measured:"Requests with measured responses in this test, including uninformative reversals.",
  meaning_following_ratio:"One minus the total distance to the reversed answer divided by that to the unchanged answer. This ratio can be negative and is undefined when answers never move.",
  mean_absolute_expected_level_shift_realigned:"Mean absolute shift in the expected answer level after restoring the original option order.",
  mean_expected_level_shift_realigned:"Average signed shift in the expected answer level after restoring the original order.",
  mean_tv:"Mean total variation. Moving 0.10 means redistributing ten percentage points of probability mass.",
  mean_tv_realigned:"Mean total variation after mapping options back to the original meanings.",
  median_tv_realigned:"Median total variation after mapping options back to the original meanings.",
  mean_tv_unrealigned:"Mean total variation before realigning options. This includes the effect of moving the answer positions.",
  flip_rate:"Share of comparisons in which the most probable answer changes.",
  requests:"Number of requests contributing to the selected test.",
  matched_presentations:"Number of matched presentations in this comparison.",
  min_matched_requests_per_variant:"Fewest matched requests for any tested variant.",
  max_matched_requests_per_variant:"Most matched requests for any tested variant.",
  replay_matched:"Number of matched unchanged replays used as controls.",
  replay_requests:"Number of unchanged requests used to measure replay variation.",
  replay_tv:"Total variation when the very same question is asked again. This is the reference for intervention effects.",
  excess_over_a2_replay_tv:"Change in probability mass beyond the variation on unchanged A2 requests.",
  archive_above_tolerance:"Replays that differ from the archived answer beyond tolerance. Intervention effects use the same-run control.",
  archive_checked:"Replays compared with an archived answer.",
  archive_exact:"Replays with exact agreement against the saved answer.",
  archive_max_difference:"Largest difference between a replayed probability and its archived value.",
  archive_tolerance:"Maximum allowed deviation for the archive check.",
  averaged_to_single_tv:"Mean distance between wording-group averages divided by mean distance between individual versions. Values below one indicate reduced sensitivity.",
  averaged_tv:"Mean total variation between the probability vectors averaged within each wording group.",
  single_tv:"Mean total variation between individual wordings drawn from different groups.",
  averaged_emd:"Earth mover’s distance between wording-group averages. This accounts for how far mass moves along ordered levels.",
  single_emd:"Earth mover’s distance between single versions on the ordered answer scale.",
  skill:"One minus averaged-answer loss divided by original-answer loss. Positive values favour averaging. Uses log loss for classification and ranked probability score for regression.",
  null_mean:"Mean similarity when correspondence between rows is broken by permutation. Compare with the measured distance correlation.",
  chance_overlap:"Neighbour overlap expected by chance at the same neighbourhood size.",
  fields:"Text fields used in the geometry comparison.",
  undefined_fields:"Fields for which the selected geometry comparison was undefined. A missing correlation is not zero."
};
function measureTitle(key){
  return ({classification_auc:"Direct ROC AUC",roc_auc:"Binary ROC AUC",roc_auc_ovr_macro:"Macro one-vs-rest AUC",
    regression_spearman:"Direct regression · Spearman ρ",spearman:"Distance correlation · Spearman ρ",
    skill:"Loss reduction from averaging",archive_above_tolerance:"Replays beyond tolerance",
    replay_tv:"Variation on repeat requests", informative_rate:"Share of informative reversals",
    ece:"Expected calibration error",mean_top_probability:"Confidence · top probability",excess_tv:"Extra change above replay",
    meaning_following_rate:"Meaning-following rate",mean_normalized_entropy:"Normalised entropy",neighbour_overlap:"Shared neighbours"})[key]
      || asText(key).replace(/\btv\b/g,"TV").replace(/\bemd\b/g,"EMD").replace(/^./,s=>s.toUpperCase());
}
function testTitle(name){
  return asText(name.replace(/consensus\/[^ ]+/,"agreement with peers").replace("profile","direct answers")
    .replace("response_bias/","response patterns · ").replace("quality","forecast quality")
    .replace("source","replay against archived answers").replace("stability/","sensitivity to ").replace("geometry/","distance vs ").replace("averaging_skill/","averaging · ")
    .replace("per_column","one field at a time").replace("joint","fields together").replace("all_requests","all requests"))
    .replace(/^./,s=>s.toUpperCase());
}
function switchPanel(p){
  const task=byId("panel-task"),focus=byId("panel-focus"),model=byId("panel-model");
  // Keep the most specific compatible restriction, including explicitly undefined swaps.
  let pool=p.cells;
  for(const [ctrl,match] of [[focus,r=>r[1]===focus.value],[task,r=>datasetIndex.get(r[1])?.task===task.value],[model,r=>r[0]===model.value]]){
    if(!ctrl.value)continue;
    const matches=pool.filter(match);
    if(matches.length)pool=matches;else ctrl.value="";
  }
  byId("panel-study").value=p.evaluation;resetArms();
  byId("panel-arm").value=panelArm(p);resetMetrics();byId("panel-metric").value=p.metric;drawPatterns();
}
function stripRow(box,name,value,points,range,activate,detail,accent="var(--blue)"){
  const row=action(box,undefined,activate,"strip-row");
  row.style.setProperty("--tone",accent);
  html("span",name,row);
  const lane=html("span",undefined,row,"lane");
  const [lo,hi]=range, x=v=>lo===hi?"50%":100*(v-lo)/(hi-lo)+"%";
  if(lo<0&&hi>0)html("i",undefined,lane,"zero").style.left=x(0);
  for(const [v,colour] of points)if(finite(v)){
    const dot=html("i",undefined,lane,"dot");dot.style.left=x(v);
    if(colour)dot.style.background=colour;
  }
  if(finite(value?.lo)&&finite(value?.hi)){
    const bar=html("i",undefined,lane,"bound");
    bar.style.left=x(value.lo);bar.style.width=100*(value.hi-value.lo)/(hi-lo||1)+"%";
  }
  if(finite(value?.v))html("i",undefined,lane,"point").style.left=x(value.v);
  html("b",value.text,row);row.title=detail;row.setAttribute("aria-label",name+" · "+detail);
}
function rangeOf(values,centre=false){
  const vals=values.filter(finite);if(!vals.length)return [0,1];
  const lo=Math.min(...vals),hi=Math.max(...vals),r=Math.max(-lo,hi)||1;
  return centre&&lo!==hi?[-r,r]:[lo,hi];
}
function scaleKey(box,range,text){
  const f=n=>Math.abs(n)>100?integer(Math.round(n)):fmt(n,3);
  const row=html("div",undefined,box,"strip-row axis-label");
  html("span",text,row);const span=html("span",undefined,row);if(range[0]===range[1])span.style.justifyContent="center";for(const n of new Set(range))html("b",f(n),span);html("span","Value",row);
}
function profileDifferences(box,diffs,model){
  const k=byId("difference-measure").value;
  const entries=diffs.filter(r=>r.measure===k&&finite(r.difference)).sort((a,b)=>a.difference-b.difference);
  if(!entries.length){note(box,"No complete paired comparison for this model and measure. Try another measure.");return;}
  const range=rangeOf(entries.flatMap(r=>[r.low,r.high,r.difference]),true);
  const level=D.confidence_levels?.[k==="utility"?"utility":"behaviour"]??.95;
  const zero=range[0]<0&&range[1]>0?" The centre line marks zero.":"";
  html("p","Selected minus other · "+preferredDirection(k)+". Lines show "+ +(100*level).toPrecision(6)+"% dataset bootstrap intervals."+zero+" Select a row to compare both models.",box,"guide");
  scaleKey(box,range,"Other model");
  for(const r of entries){
    const text=signed(r.difference);
    const interval=r.interval==="–"?" · interval unavailable":" · "+r.interval;
    stripRow(box,label(r.other),{v:r.difference,lo:r.low,hi:r.high,text},[],range,
      ()=>{metricPicker.value=k;openPair(model,r.other);},text+interval+" · "+r.datasets+" datasets",
      r.low>0||r.high<0?"var(--violet)":"var(--muted)");
  }
}
function drawAxisRows(rows){
  const k=byId("axis-view").value,m=MEASURES[k],box=byId("axis-plot");
  box.replaceChildren();box.hidden=!m;byId("comparison-body").hidden=!!m;
  byId("display-mode").hidden=!!m;
  const help=byId("axis-hint");
  if(!m)return;
  const stat=c=>axes.get(c+"|"+k);
  const counts=rows.map(stat).filter(Boolean);
  const n=counts[0]?.expected_datasets;
  help.textContent=axisInfo[k]+" "+preferredDirection(k)+".";
  const values=rows.filter(c=>finite(m.values[c])).sort((a,b)=>(m.values[a]-m.values[b])*(m.better==="higher"?-1:1));
  const bounds=rangeOf(values.flatMap(c=>[m.values[c],stat(c)?.ci_low,stat(c)?.ci_high]));
  const level=D.confidence_levels?.behaviour??.95;
  html("p",values.length+" of "+rows.length+" selected models measured"+(n?" on all "+n+" eligible datasets · "+Number((100*level).toFixed(2))+"% bootstrap intervals":"")+
    ". The vertical tick marks the median. Choose a row to inspect "+(n?"the datasets.":"the model."),box,"guide");
  scaleKey(box,bounds,"Model");
  const median=answerMedian(values.map(c=>m.values[c]).sort((a,b)=>a-b));
  for(const c of [...values,...rows.filter(c=>!finite(m.values[c]))]){
    const r=stat(c),v=m.values[c];
    const text=finite(v)?fmt(v,k==="cost"?1:4):r?.status==="partial"?r.datasets+"/"+r.expected_datasets:"—";
    stripRow(box,label(c),{v,text,lo:r?.ci_low,hi:r?.ci_high},[],bounds,()=>matrixKeys.includes(k)?openMatrix(k,c):openProfile(c),
      caption(k)+" "+text+(finite(r?.ci_low)?" ["+fmt(r.ci_low,4)+", "+fmt(r.ci_high,4)+"]":""),answerTone(k));
    const lane=box.lastElementChild.querySelector(".lane");
    if(lane&&finite(median)&&finite(v)){
      html("i",undefined,lane,"middle").style.left=(100*(median-bounds[0])/(bounds[1]-bounds[0]||1))+"%";
      box.lastElementChild.title+=" · median "+fmt(median);
    }
  }
}
function drawTestChart(p,cells){
  const box=byId("test-chart"),ref=byId("reference-band");box.replaceChildren();ref.replaceChildren();
  byId("test-name").textContent=p?p.evaluation+" · "+measureTitle(p.metric):"Select a test";
  const fields=distinct(cells.map(r=>r[1])),models=distinct(cells.map(r=>r[0]));
  byId("test-scope").textContent=p?testTitle(panelArm(p))+" · "+models.length+" models · "+fields.length+" datasets":"";
  for(const btn of byId("presets").querySelectorAll("button"))btn.setAttribute("aria-pressed",String(btn.testPanel===p));
  if(!cells.length)return;
  const range=rangeOf(p.cells.map(r=>r[2]),p.cells.some(r=>finite(r[2])&&r[2]<0));
  const single=fields.length===1||models.length===1;
  const asModels=fields.length===1||models.length>1;
  const names=asModels?models:fields;
  const describe=id=>asModels?label(id):dataName(id);
  const entries=names.map(id=>{
    const points=cells.filter(r=>r[asModels?0:1]===id),values=points.map(r=>r[2]).filter(finite);
    return {id,points,v:values.length?Math.max(...values):null};
  });
  const title=single?"Select a value for the exact result.":"Each dot represents one dataset. Select a model to expand its results by dataset. The table below gives every value.";
  html("p",(fields.length===1?dataName(fields[0])+" · ":models.length===1?label(models[0])+" · ":"")+title,box,"guide");
  scaleKey(box,range,asModels?"Model":"Dataset");
  for(const {id,points,v} of entries.sort((a,b)=>single?(b.v??-Infinity)-(a.v??-Infinity):describe(a.id).localeCompare(describe(b.id)))){
    const n=points.filter(r=>finite(r[2])).length;
    const text=single?(finite(v)?Number.isInteger(v)?integer(v):fmt(v,4):"—"):n+"/"+fields.length;
    stripRow(box,describe(id),{text,v:single?v:null},single?[]:points.map(r=>[r[2],taskColor(datasetIndex.get(r[1])?.task)]),range,
      ()=>{if(single){const [c,d,value]=points[0];openCell(c,d,measureTitle(p.metric),value,p);}
        else{byId("panel-model").value=id;drawPatterns();byId("test-name").scrollIntoView({block:"start"});}},
      single?text:n+" measured datasets. Show results by dataset.",asModels?color(id):taskColor(datasetIndex.get(id)?.task));
  }
  if(!single)box.querySelector(".axis-label span:last-child").textContent="Coverage";
  if(!single||!asModels){
    const key=html("div",undefined,box,"task-dots");
    for(const t of distinct(fields.map(d=>datasetIndex.get(d)?.task)))html("span","● "+asText(t),key).style.color=taskColor(t);
  }
  if(p.evaluation==="A3")geometryControls(ref,p,fields,models);
}
function geometryControls(box,p,fields,models){
  const encoders=panels.filter(q=>q.evaluation==="A3"&&q.metric===p.metric);
  const tools=html("div",undefined,box,"tools");
  html("strong","Compare embeddings",tools);
  for(const q of encoders){
    const btn=action(tools,asText(q.arm.split("/").at(-1)),()=>switchPanel(q));
    btn.setAttribute("aria-pressed",String(p===q));
  }
  if(fields.length!==1){
    html("p","Choose one dataset above to see all encoders and their reference comparisons side by side.",box,"guide");
    return;
  }
  const d=fields[0];
  const table=html("table",undefined,html("div",undefined,box,"scroll"));
  const head=html("tr",undefined,html("thead",undefined,table));
  html("th",dataName(d),head);
  for(const q of encoders)html("th",asText(q.arm.split("/").at(-1)),head);
  const body=html("tbody",undefined,table);
  for(const c of models){
    const tr=html("tr",undefined,body);html("th",label(c),tr);
    for(const q of encoders){
      const v=q.cells.find(r=>r[0]===c&&r[1]===d)?.[2];
      const td=html("td",undefined,tr);
      if(finite(v))action(td,fmt(v,4),()=>openCell(c,d,measureTitle(q.metric),v,q),"text-link");else td.textContent="—";
    }
  }
  const controls=(D.controls||[]).filter(r=>r.dataset===d&&r.status==="ok"&&r.metric===p.metric&&r.evaluation==="A3"&&r.kind==="embedder");
  if(controls.length){
    html("p","Encoder pairs on the same dataset · "+controls.map(r=>asText(r.component)+" vs "+asText(r.arm.split("/").at(-1))+" "+fmt(r.value,4)).join("  /  "),box,"guide");
  }
}

for(const k of boardAxes)if(MEASURES[k]?.has)option("axis-view",k,caption(k)+" · plot");
for(const k of distinct(D.model_differences.map(r=>r.measure)))option("difference-measure",k,caption(k));
byId("difference-measure").onchange=linkedProfile;
byId("axis-view").onchange=drawComparison;

byId("panel-more").onclick=()=>{
  const btn=byId("panel-more");
  btn.setAttribute("aria-expanded",String(btn.getAttribute("aria-expanded")!=="true"));
  byId("panel-tools").classList.toggle("expanded",btn.getAttribute("aria-expanded")==="true");
};
byId("paired-link").onclick=()=>navigate("predictors");
if(D.repository){
  linkOut(byId("b1-ref"),D.repository+"/blob/main/notebooks/B/B1.ipynb","github.com");
  linkOut(byId("b-ref"),D.repository+"/blob/main/notebooks/B/B_synthesis.ipynb","github.com");
}
