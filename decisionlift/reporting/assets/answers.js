// The format and frozen comparison set travel with the Dataset.
const answerSpec=D.answer_reporting, answerView=byId("axis-view");
const answerRecords=new Map(D.leaderboard.map(r=>[r.component,r]));
const answerMedian=vs=>vs.length?(vs[Math.floor(vs.length/2)]+vs[Math.floor((vs.length-1)/2)])/2:null;
const geoPanels=panels.filter(p=>p.evaluation==="A3"&&p.metric==="spearman"&&p.arm.startsWith("geometry/"));
const hasProfile=[2,3].includes(answerSpec?.version)&&D.leaderboard.some(r=>finite(r.a1_relative));
const hasGeometry=!!answerSpec?.geometry&&D.leaderboard.some(r=>finite(r.a3_similarity));
const answerNames={a1_relative:"A1 score",a2_relative:"A2 score",a1_a2_relative:"A1 + A2",a3_similarity:"Distance ρ"};
const answerGroups={
  a1:{title:"A1 · Direct answers",view:"a1",tone:"blue",keys:answerSpec?.groups.a1||["binary_auc","multiclass_auc","regression_rho","calibration"]},
  a2:{title:"A2 · Robustness",view:"a2",tone:"teal",keys:answerSpec?.groups.a2||["validity","stability","field_order","option_order"]},
  a3:{title:"A3 · Similarity",view:"geometry",tone:"violet",keys:["a3_similarity"]},
  cost:{title:"Cost",view:"cost",tone:"orange",keys:["cost"]},
  both:{title:"Combined",tone:"ink",keys:["a1_a2_relative"]}
};
const metricGroup=k=>({a1_relative:"a1",a2_relative:"a2"}[k]||
  Object.keys(answerGroups).find(g=>answerGroups[g].keys.includes(k))||"a1");
const hasAxis=k=>MEASURES[k]?.has||D.behaviour.some(r=>r.axis===k&&finite(r.observed_value));
const answerTone=k=>"var(--"+answerGroups[metricGroup(k)].tone+")";
const hardware=distinct(D.cost.filter(r=>finite(r[D.cost_metric])).map(r=>r.hardware).filter(Boolean));
const scores=byId("score-scale"),ranks=byId("rank-state");
const useScale=()=>hasProfile&&scores.value==="normalised";
const useRanks=()=>ranks.value==="on";
const groupOfView=()=>answerView.value==="geometry"?"a3":MEASURES[answerView.value]?metricGroup(answerView.value):answerView.value;
const isTable=()=>["overview","a1","a2","summary"].includes(answerView.value);
for(const [v,t] of [["a1","Direct answers"],["a2","Robustness"],["geometry","Encoders"],["summary","Group averages"],["normalised","Previous 0–100 view"]])
  option("axis-view",v,t);
function scoreView(key) {
  answerView.value=key;
  if(!answerView.value)answerView.value="overview";
  if(key==="summary"){scores.value="normalised";board.key="a1_a2_relative";board.ascending=useRanks();}
  drawComparison();
}
for(const btn of document.querySelectorAll("[data-scale]")){
  btn.disabled=!hasProfile&&btn.dataset.scale==="normalised";
  btn.onclick=()=>{
    scores.value=btn.dataset.scale;
    if(!isTable()||answerView.value==="summary")answerView.value="overview";
    if(useScale()&&answerView.value==="overview"){
      answerView.value="summary";board.key="a1_a2_relative";board.ascending=useRanks();
    }
    if(useScale()&&byId("display-mode").value==="intervals")byId("display-mode").value="bars";
    const col=answerColumns([]).find(x=>x.key===board.key);
    if(col)board.ascending=col.lower;
    drawComparison();
  };
}
byId("ranking").onclick=()=>{
  ranks.value=useRanks()?"off":"on";
  if(!isTable())answerView.value="overview";
  if(useRanks()&&byId("display-mode").value==="intervals")byId("display-mode").value="bars";
  const col=answerColumns([]).find(x=>x.key===board.key);
  if(col)board.ascending=col.lower;
  drawComparison();
};
function answerColumns(all){
  const view=answerView.value;
  const details=["a1","a2"].includes(view);
  const keys=(view==="summary"&&useScale())?["a1_relative","a2_relative","a1_a2_relative","a3_similarity","cost"]:
    details?answerGroups[view].keys:[...answerGroups.a1.keys,...answerGroups.a2.keys,"a3_similarity","cost"];
  return keys.filter(k=>k==="a3_similarity"?hasGeometry:hasAxis(k)||k.endsWith("_relative")).map(key=>{
    const group=metricGroup(key),aggregate=key.endsWith("_relative"),similar=group==="a3",cost=group==="cost";
    const scaled=useScale()&&!similar&&!cost;
    const source=scaled&&!aggregate?"relative_"+key:cost?D.cost_metric||key:key;
    const raw=c=>MEASURES[key]?.values[c]??answerRecords.get(c)?.[key];
    const value=c=>scaled?answerRecords.get(c)?.[source]:raw(c);
    const ascending=!scaled&&MEASURES[key]?.better==="lower";
    const ranked=useRanks()&&!similar&&(!cost||hardware.length===1);
    const places=ranked?rankColumn(all.map(c=>[c,value(c)]),ascending):null;
    const cell=c=>ranked?places.get(c):value(c);
    const lower=ranked||ascending;
    const values=all.map(value).filter(finite);
    const lo=scaled?0:Math.min(0,...values),hi=scaled?100:Math.max(key==="validity"?1:0,...values);
    const n=D.behaviour.find(r=>r.axis===key)?.expected_datasets;
    const info=axisInfo[key]||(similar?"Rank correlation between distance matrices. Similarity has no preferred direction.":"Equal-weight descriptive average. Select a score to see its inputs.");
    const title=answerNames[key]||(!details&&({calibration:"Cal. error",field_order:"Fields Δ",option_order:"Options Δ"}[key]))||caption(key);
    const labelN=similar?"n = "+D.dataset_count:cost?(hardware.length===1?String(hardware[0]).toUpperCase():"Measured"):
      aggregate?(key==="a1_a2_relative"?"50 : 50":answerGroups[group].keys.length+" measures"):"n = "+(n??"—");
    const sub=ranked?"Rank / "+places.size:similar?labelN:(lower?"↓ ":"↑ ")+labelN;
    return {key,group,source,ranked,places,cell,value,raw,lo,hi,lower,scaled,similar,cost,aggregate,n,info,title,sub};
  });
}
function drawAnswerCell(td,col,c){
  const {key,ranked,cell,value,lo,hi,group,similar,cost,scaled,aggregate}=col;
  td.dataset.key=key;td.dataset.group=group;td.dataset.label=col.title;
  const v=cell(c),r=axes.get(c+"|"+key);
  const fmtV=x=>fmt(x,cost||scaled?1:3);
  const extra=ranked&&finite(v)?" · value "+fmtV(value(c)):"";
  const display=finite(v)?ranked?"#"+v:fmtV(v):r?.status==="partial"?r.datasets+"/"+r.expected_datasets:"—";
  const go=()=>aggregate?showBreakdown(c,key):similar?scoreView("geometry"):scaled?showScale(c,key):
    matrixKeys.includes(key)?openMatrix(key,c):openProfile(c);
  const btn=action(td,display,go,"cell");
  const interval=finite(r?.ci_low)&&finite(r?.ci_high)?"["+fmt(r.ci_low)+", "+fmt(r.ci_high)+"]":"";
  const metric=scaled&&!aggregate?" · raw "+fmt(col.raw(c)):"";
  const partial=!finite(v)?r?.status==="partial"?" · incomplete dataset coverage":" · insufficient coverage":"";
  btn.title=label(c)+" · "+col.title+" "+display+extra+metric+partial+(interval?" · raw interval "+interval:"");
  btn.setAttribute("aria-label",btn.title+" · "+(aggregate?"Show components":similar?"Compare encoders":cost?"Open model profile":"Inspect datasets"));
  if(!finite(v)){td.classList.add("partial");return;}
  if(ranked&&v===1)btn.classList.add("first-rank");
  if(byId("display-mode").value==="numbers")return;
  const bar=html("i",undefined,btn);
  bar.style.left=(ranked?0:100*(Math.min(0,v)-lo)/(hi-lo||1))+"%";
  bar.style.width=(ranked?100*(col.places.size-v+1)/col.places.size:100*Math.abs(v)/(hi-lo||1))+"%";
  if(byId("display-mode").value==="intervals"&&interval&&!ranked&&!scaled)html("small",interval,td,"ci");
}

const routeData=[
  ["a1","A1","Direct answers","binary_auc","Binary AUC"],
  ["a2","A2","Robustness","validity","Meaning-following"],
  ["a3","A3","Similarity","a3_similarity","Distance ρ"],
  ["cost","","Extraction cost","cost","GPU s per 1,000"]
];
for(const [g,id,title,key,metric] of routeData){
  if(g==="a3"?!hasGeometry:!hasAxis(key))continue;
  const btn=action(byId("routes"),undefined,()=>scoreView(groupOfView()===g?"overview":answerGroups[g].view));
  btn.dataset.axis=key;btn.dataset.group=g;btn.style.setProperty("--tone",answerTone(key));
  const top=html("span",undefined,btn,"route-title");
  if(id)html("b",id,top);
  html("strong",title,top);html("span","↗",top);
  const summary=html("span",undefined,btn,"route-fact");
  html("b",undefined,summary);html("small",key==="cost"?caption(key):metric,summary);
  html("span",undefined,btn,"route-dots");
}
function routeFacts(rows){
  for(const btn of byId("routes").children){
    const k=btn.dataset.axis,g=btn.dataset.group;
    const val=c=>answerRecords.get(c)?.[k]??MEASURES[k]?.values[c];
    const values=rows.map(val).filter(finite).sort((a,b)=>a-b);
    const median=answerMedian(values),line=btn.querySelector(".route-dots");
    line.replaceChildren();
    btn.setAttribute("aria-pressed",String(groupOfView()===g));
    const show=v=>k==="validity"?fmt(v*100,1)+"%":fmt(v,k==="cost"?1:3);
    const fact=btn.querySelector(".route-fact b");
    fact.textContent=values.length?show(median):"—";
    if(values.length){
      const lo=values[0],hi=values.at(-1),place=v=>lo===hi?"50%":(1+98*(v-lo)/(hi-lo))+"%";
      html("span",show(lo),line);
      const points=html("span",undefined,line,"route-scale");
      for(const v of values)html("i",undefined,points).style.left=place(v);
      html("b",undefined,points).style.left=place(median);html("span",show(hi),line);
    }
    const n=D.behaviour.find(r=>r.axis===k)?.expected_datasets;
    btn.title=answerGroups[g].title+" · "+(g==="a3"?"Distance ρ":caption(k))+" median "+fact.textContent+" across "+values.length+
      " measured models"+(n?", "+n+" datasets":"")+". Dots show individual models. Click to explore.";
    btn.setAttribute("aria-label",btn.title);
  }
}
function testShortcuts(group){
  const block=byId("answer-switch");block.replaceChildren();block.hidden=true;
  const links=group==="a2"?[
    ["Replay vs archive","source","archive_above_tolerance",null],
    ["Repeat variation","wording_averaging","replay_tv","joint"],
    ["Informative swaps","meaning_swap","informative_rate","all_requests"],
    ["Averaging wording","averaging_skill/wording","skill","average_vs_original"],
    ["Averaging fields","averaging_skill/field_order","skill","average_vs_original"],
    ["Averaging options","averaging_skill/option_order","skill","average_vs_original"]]:
    group==="a1"?[["Confidence","profile","mean_top_probability","joint"],["Entropy","profile","mean_normalized_entropy","joint"]]:[];
  for(const [text,arm,metric,variant] of links){
    const p=panels.find(x=>x.arm===arm&&x.metric===metric&&x.variant===variant);
    if(!p)continue;
    if(block.hidden){block.hidden=false;html("strong",group==="a2"?"Controls & averaging":"More A1 tests",block);}
    action(block,text+" ↗",()=>selectPanel(p));
  }
}
function drawAnswers(rows){
  const key=answerView.value,g=groupOfView(),geo=key==="geometry",table=isTable();
  const box=byId("answer-plot"),path=byId("view-path"),strip=byId("metric-strip");
  box.replaceChildren();box.hidden=!geo;
  path.replaceChildren();strip.replaceChildren();
  const focused=["a1","a2","a3","cost"].includes(g);
  byId("routes").hidden=focused;
  routeFacts(rows);
  byId("comparison").classList.toggle("plotting",!table);
  byId("ranking").hidden=!table;
  document.querySelector(".scale-switch").hidden=!table;
  for(const b of document.querySelectorAll("[data-scale]"))b.setAttribute("aria-pressed",String(b.dataset.scale===scores.value&&table));
  byId("ranking").setAttribute("aria-pressed",String(useRanks()&&table));
  if(focused) {
    action(path,"← Overview",()=>scoreView(useScale()?"summary":"overview"),"back");
    html("strong",answerGroups[g].title,path).style.color="var(--"+answerGroups[g].tone+")";
    if(g==="a2")html("span","Change one part of a request at a time. Δ is the extra probability mass moved beyond replay.",path);
    if(g==="a1")html("span","Score the original probabilities on joint text. Each task family uses its own measure.",path);
  }else if(useScale()){
    for(const [v,t] of [["summary","Group averages"],["overview","All measures"]]){
      const btn=action(path,t,()=>scoreView(v));btn.setAttribute("aria-pressed",String(key===v));
    }
    const n=rows.filter(c=>finite(answerRecords.get(c)?.a1_a2_relative)).length;
    html("span",n+" of "+rows.length+" models have a complete A1 + A2 score",path);
  }
  path.hidden=!path.childElementCount;
  strip.hidden=!["a1","a2"].includes(g);
  if(!strip.hidden){
    for(const k of [g,...answerGroups[g].keys]){
      if(k!==g&&!MEASURES[k]?.has)continue;
      const btn=action(strip,k===g?"Table":caption(k)+" · plot",()=>scoreView(k));
      btn.dataset.key=k;btn.setAttribute("aria-pressed",String(key===k));
      btn.style.setProperty("--metric","var(--"+answerGroups[g].tone+")");
    }
  }
  testShortcuts(g);
  drawAxisRows(rows);
  const mode=byId("display-mode");
  mode.querySelector('[value="intervals"]').disabled=useScale()||useRanks();
  if((useScale()||useRanks())&&mode.value==="intervals")mode.value="bars";
  const hint=byId("axis-hint");
  if(table){
    hint.textContent=useRanks()?"#1 is best on each measure across the full release. Ties share rank. Filters keep ranks fixed. A3 stays in correlation units.":
      useScale()?"Higher is better on the 0–100 scale. A1 and A2 each get half of the combined score. A3 and cost keep their units.":
      focused?"Select a plot for raw values and uncertainty, or a cell for the scores by dataset.":
      "Cards show medians for the filtered models. Choose a card to explore its measures. Arrows mark the preferred direction.";
  }else if(geo){
    hint.textContent="A3 compares how each representation orders the distances between pairs of rows.";
    byId("comparison-body").hidden=true;mode.hidden=true;
    if(rows.length)drawGeometry(box,rows);else note(box,"No models match these filters.");
  }
  byId("compare-caption").textContent=table?(
    (useRanks()?"Ranks use unrounded "+(useScale()?"normalised scores":"original values")+". ":"")+
    "n counts eligible datasets. Δ subtracts replay variation. A fraction shows coverage when a score cannot be estimated. "+
    "GPU s / 1k measures extraction time for 1,000 requests."): "";
}
byId("score-help").onclick=()=>{
  const dialog=byId("answer-detail"),body=byId("answer-inputs");body.replaceChildren();
  byId("answer-title").textContent="How to compare the models";
  const section=(name,detail)=>{html("h3",name,body);html("p",detail,body);};
  section("A1 · Direct answers","Binary and macro AUC measure class separation. Regression ρ compares answer levels with the order of target values. Calibration error measures how closely confidence matches accuracy.");
  section("A2 · Robustness","Meaning-following rewards following a reversed definition when doing so changes the correct interpretation. For wording, field order and option order, smaller changes are better. Each Δ subtracts the variation on a fresh replay. Order comparisons use joint inputs.");
  section("A3 · Similarity and cost","A3 compares distances with embedding models. Higher correlation need not be better. GPU seconds per 1,000 requests exclude downstream training. Compare timing on the same hardware.");
  if(hasProfile){
    const n=Object.keys(answerSpec.reference).length;
    section("Normalised scores · reporting v"+answerSpec.version,"Within each dataset, the weakest and strongest reference values set 0 and 100. Lower errors count as better. All ties get 50. Scores outside the reference range stop at the endpoints. Small raw gaps can fill the scale. The reference uses "+n+" fixed revisions, "+(n-answerSpec.omit_from_validity_reference.length)+" for meaning-following.");
    section("Exploratory averages","First average datasets within each measure. A1 averages "+answerSpec.groups.a1.length+" measures. A2 averages "+answerSpec.groups.a2.map(caption).join(", ")+". The two groups contribute equally. Missing values prevent an average. Replay and averaging checks, A3 and cost stay separate.");
  }
  section("Ranks and uncertainty","Rank each column across all eligible models in this release, before filtering. Exact ties share the same position, for example 1, 2, 2, 4. A new release may change ranks. Ranks describe ordering only. Check uncertainty in raw values using Show intervals.");
  dialog.showModal();
};
function showScale(c,key,fromGroup){
  const rows=D.site_per_dataset.filter(r=>r.component===c&&r.measure===key);
  const dialog=byId("answer-detail"),body=byId("answer-inputs");
  if(!rows.some(r=>finite(r.relative_100))){
    if(dialog.open)dialog.close();
    openMatrix(key,c);
    return;
  }
  body.replaceChildren();
  byId("answer-title").textContent=label(c)+" · "+caption(key);
  if(fromGroup)action(body,"← Group breakdown",()=>showBreakdown(c,fromGroup),"text-link");
  const score=answerRecords.get(c)?.["relative_"+key];
  const rule=MEASURES[key].better==="lower"?"The smallest value scores 100.":"The largest value scores 100.";
  const title=finite(score)?"Mean "+fmt(score,2)+" / 100":"Incomplete coverage";
  html("p",title+" · "+rule+" Scores use fixed reference models. Rows show the minimum and maximum raw reference values on each dataset.",body);
  const items=rows.map(r=>({...r,name:dataName(r.dataset)}));
  const table=html("div",undefined,body,"scroll score-panel");
  sortableTable(table,items,[
    {name:"Dataset",value:r=>r.name,build:(td,r)=>action(td,r.name,()=>{dialog.close();openMatrix(key,c,r.dataset);},"text-link")},
    {name:"Raw",value:r=>r.value,display:r=>fmt(r.value,4)},
    {name:"Min",value:r=>r.reference_min,display:r=>fmt(r.reference_min,4)},
    {name:"Max",value:r=>r.reference_max,display:r=>fmt(r.reference_max,4)},
    {name:"0–100",value:r=>r.relative_100,build:(td,r)=>{
      const cell=html("b",fmt(r.relative_100,1),td);
      if(finite(r.relative_100))cell.style.setProperty("--score",r.relative_100+"%");
    }}
  ],4,false);
  const actions=html("div",undefined,body,"tools");
  action(actions,"Compare models →",()=>{dialog.close();openMatrix(key,c);},"primary");
  for(const ext of ["csv","json"])action(actions,ext.toUpperCase()+" ↓",()=>download("scores-"+key,items,ext));
  if(!dialog.open)dialog.showModal();
}
function showBreakdown(c,key){
  const dialog=byId("answer-detail"),body=byId("answer-inputs");body.replaceChildren();
  byId("answer-title").textContent=label(c)+" · "+answerNames[key];
  const r=answerRecords.get(c);
  html("p","Original measure and relative score out of 100. Choose a measure for the underlying datasets.",body,"guide");
  for(const [group,keys] of Object.entries(answerSpec.groups)){
    if(key!=="a1_a2_relative"&&key!==group+"_relative")continue;
    html("h3",answerNames[group+"_relative"]+" · "+(finite(r[group+"_relative"])?fmt(r[group+"_relative"],1):"incomplete"),body);
    for(const axis of keys){
      const stat=axes.get(c+"|"+axis);
      const btn=action(body,undefined,()=>showScale(c,axis,key),"score-input");
      html("span",caption(axis)+" →",btn);html("span",fmt(r[axis],4),btn);html("b",fmt(r["relative_"+axis],1),btn);
      html("small",(stat?.datasets??0)+" / "+(stat?.expected_datasets??"—")+" datasets · "+preferredDirection(axis),btn);
    }
  }
  if(!finite(r[key]))html("p","A partial measure prevents averaging. No missing value is replaced by a zero.",body,"note");
  if(!dialog.open)dialog.showModal();
}
function drawGeometry(box,rows){
  const refs=geoPanels.filter(p=>answerSpec.geometry.includes(p.arm.split("/")[1]));
  html("p","Each encoder gets the same weight. Each correlation averages "+D.dataset_count+" datasets. Higher ρ means more similar distances, with no implied benefit to prediction.",box,"guide");
  const readings=rows.map(c=>{
    const row={component:c,model:fullLabel(c),mean:answerRecords.get(c)?.a3_similarity};
    for(const p of refs){
      const vs=p.cells.filter(x=>x[0]===c&&finite(x[2])).map(x=>x[2]);
      row[p.arm]=vs.length===D.dataset_count?vs.reduce((a,b)=>a+b,0)/vs.length:null;
    }
    return row;
  });
  const tools=html("div",undefined,box,"tools");
  for(const ext of ["csv","json"])action(tools,"Encoder means · "+ext.toUpperCase()+" ↓",()=>download("A3-encoders",readings,ext));
  const table=html("div",undefined,box,"scroll geometry-table");
  sortableTable(table,readings,[
    {name:"Model",value:r=>label(r.component),build:(td,r)=>action(td,label(r.component),()=>openProfile(r.component),"text-link")},
    ...refs.map(p=>({name:asText(p.arm.split("/")[1]),value:r=>r[p.arm],build:(td,r)=>{
      const btn=action(td,fmt(r[p.arm],4),()=>selectPanel(p,r.component));
      btn.title=label(r.component)+" · "+p.arm+" · inspect datasets";
      if(finite(r[p.arm]))btn.style.background="color-mix(in srgb,var(--violet) "+Math.min(42,Math.abs(r[p.arm])*140)+"%,var(--bg))";
    }})),
    {name:"Mean ρ",value:r=>r.mean,display:r=>fmt(r.mean,4)}
  ],0,true);
}
byId("answer-close").onclick=()=>byId("answer-detail").close();
