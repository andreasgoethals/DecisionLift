// Linked views use exact release identities. All untrusted strings go through textContent.
const finite = Number.isFinite;
const signed = (v,places=4) => (v>0?"+":"")+fmt(v,places);
const pct = n => fmt(100*n,1)+"%";
const modelIndex = new Map(D.models.filter(r=>r.kind==="decision").map(r=>[r.component,r]));
const datasetIndex = new Map(catalogue.map(r=>[r.id,r]));
const dataName = d => datasetIndex.get(d)?.name || d;
const taskColor = t => ({binary_classification:"var(--teal)",multiclass_classification:"var(--violet)",regression:"var(--orange)"})[t] || "var(--blue)";
const validModel = c => Object.values(MEASURES).some(m=>finite(m.values[c])) ||
  D.behaviour.some(r=>r.component===c && finite(r.observed_value)) || D.leaderboard.some(r=>r.component===c && (r.datasets>0 || r.score_review==="pending_review"));
const observed = COMPONENTS.filter(validModel);
const matrixKeys = distinct(D.site_per_dataset.map(r=>r.measure));
const boardAxes=["binary_auc","multiclass_auc","regression_rho","calibration","validity","stability","field_order","option_order","cost"];
const shortNames = {binary_auc:"Binary AUC",multiclass_auc:"Macro AUC",regression_rho:"Regression ρ",
  validity:"Meaning",stability:"Wording Δ",field_order:"Field order Δ",option_order:"Option order Δ",calibration:"Calibration error",cost:"GPU s / 1k",utility:"Utility"};
const caption = k => k==="cost" && D.cost_metric!=="gpu_seconds_per_1000_requests" ? MEASURES.cost.name : shortNames[k] || MEASURES[k]?.name || asText(k);
const preferredDirection = k=> MEASURES[k]?.better==="higher"?"Higher is better":"Lower is better";
const axisInfo = {
  binary_auc:"Chance that a positive example outranks a negative one. Ties count half. Based on joint text alone.",
  multiclass_auc:"One ROC AUC per class against all other classes, then a simple mean over classes. Joint text only.",
  regression_rho:"Spearman correlation between the expected answer level and the observed outcome. The levels give an ordering. B1 uses R² for fitted predictions.",
  validity:"After a swap, 80/20 should become 20/80. A 50/50 answer cannot distinguish them. We count moves closer to the reversal, with half credit for ties, when total variation from the reversal is at least 0.10.",
  stability:"Extra probability mass moved by rewording a question, after subtracting the change on replay.",
  field_order:"Extra probability mass moved when the same fields are presented in reverse order, beyond ordinary replay variation.",
  option_order:"Extra probability mass moved when the options are reversed and mapped back to their original classes, beyond replay variation.",
  calibration:"Gap between confidence and observed accuracy on classification tasks, averaged across confidence bins.",
  utility:"Change in held-out prediction relative to the remaining room for improvement.",
  cost:"Time to extract decision features on the recorded hardware."
};
function action(parent,name,handler,cls) {
  const b=html("button",name,parent,cls);b.type="button";b.onclick=handler;return b;
}
function enableMark(g,title,activate) {
  g.setAttribute("role","button");g.setAttribute("tabindex","0");g.setAttribute("aria-label",title);
  el("title",{},g,title);
  g.onclick=activate;
  g.onkeydown=e=>{if(["Enter"," "].includes(e.key)){e.preventDefault();activate();}};
}
function wireFiles(id,rows) {
  for (const ext of ["csv","json"]) {
    const b=byId(id+"-"+ext);b.disabled=!rows.length;
    b.onclick=()=>download(id,rows,ext);
  }
}
function setGroupVisible(id,open) {
  const b=byId(id);b.setAttribute("aria-expanded",String(open));byId(b.getAttribute("aria-controls")).hidden=!open;
}
function openProfile(c){byId("profile-model").value=c;navigate("profiles");}
function openData(d) {
  byId("clear-data").click();activeDataset=d;navigate("catalogue");
  byId("dataset-list").querySelector('[aria-pressed=true]')?.scrollIntoView({block:"nearest"});
}
const checksFor = c => D.a2_checks.filter(x=>x.component===c && x.archive_checked>0);
for(const key of ["family","provider"]) {
  byId(key).replaceChildren(byId(key).options[0]);
  for(const name of distinct(observed.map(c=>modelIndex.get(c)?.[key]))) option(key,name,asText(name));
}
for(const k of boardAxes)
  if(MEASURES[k]?.has)option("threshold-metric",k,caption(k));
const pins = new Set();
const mobileTools=byId("expand-board");
function expandBoard(open){
  mobileTools.setAttribute("aria-expanded",String(open));byId("comparison").classList.toggle("expanded",open);
}
mobileTools.onclick=()=>expandBoard(mobileTools.getAttribute("aria-expanded")!=="true");
byId("phone-pair").onclick=()=>byId("pair-start").click();
const axes = new Map(D.behaviour.map(r=>[r.component+"|"+r.axis,r]));
board.search=c=>{const r=modelIndex.get(c);return [fullLabel(c),r?.provider,r?.family,r?.revision].join(" ");};
board.refine=c=>{
  const r=modelIndex.get(c);
  if(["family","provider"].some(k=>byId(k).value && r?.[k]!==byId(k).value))return false;
  const replay=byId("replay").value, checks=checksFor(c);
  if(replay && (!checks.length || checks.some(x=>x.archive_above_tolerance>0)!==(replay==="above")))return false;
  const v=MEASURES[byId("threshold-metric").value]?.values[c];
  const min=byId("threshold-min").value,max=byId("threshold-max").value;
  return (!min || (finite(v) && v>=Number(min))) && (!max || (finite(v) && v<=Number(max)));
};
board.record=(c,r)=>{
  const row={component:c,display_name:fullLabel(c),revision:modelIndex.get(c)?.revision,
    [D.cost_metric||"cost"]:MEASURES.cost?.values[c]??null,hardware:r?.hardware??null};
  if(r)for(const key of Object.keys(r))if(/^(relative_(?!score)|a[123]_)/.test(key))row[key]=r[key];
  for(const k of boardAxes){
    const a=axes.get(c+"|"+k);if(!a)continue;
    row[k]=a.value;
    for(const f of ["status","datasets","expected_datasets","ci_low","ci_high"])
      row[k+"_"+f]=a[f]??null;
  }
  return row;
};
function pinBar() {
  const node=byId("selection-info");node.replaceChildren();node.hidden=!pins.size;
  for(const m of pins)action(node,label(m)+" ×",()=>{pins.delete(m);drawComparison();});
  if(pins.size===1)html("span","Select a second model to compare.",node);
  if(pins.size===2)action(node,"Compare this pair →",()=>openPair(...pins),"primary");
  const enough=new Set([...pins,...board.rows.map(r=>r.component)]).size>=2;
  for(const key of ["pair-start","phone-pair"])byId(key).disabled=!enough;
  document.querySelectorAll(".pin").forEach(box=>{
    box.checked=pins.has(box.value);box.disabled=!box.checked && pins.size===2;
  });
}
board.checkbox=(td,c)=>{
  const check=html("input",undefined,td,"pin");check.type="checkbox";check.value=c;
  check.setAttribute("aria-label","Compare "+label(c));check.checked=pins.has(c);check.disabled=!check.checked && pins.size===2;
  check.onchange=()=>{check.checked ? pins.add(c):pins.delete(c);pinBar();};
};
board.onResults=rows=>{
  drawAnswers(rows);pinBar();byId("selected-json").disabled=!rows.length;
  byId("comparison-body").classList.toggle("dense",byId("density").value==="compact");
  const count=["provider","family","replay","threshold-min","threshold-max"].filter(k=>byId(k).value).length;
  const active=count+Number(!!byId("find").value)+Number(!!byId("model-access").value)+Number(byId("coverage").value!=="all");
  mobileTools.textContent="Search & filters"+(active?" ("+active+")":"");
  byId("filters").textContent=count?"More filters ("+count+")":"More filters";
};
byId("selected-json").onclick=()=>download("selection",board.rows,"json");
byId("filters").onclick=()=>setGroupVisible("filters",byId("extra-filters").hidden);
for(const id of ["provider","family","replay","density","threshold-metric"])byId(id).onchange=drawComparison;
for(const id of ["threshold-min","threshold-max"])byId(id).oninput=drawComparison;
byId("pair-start").onclick=()=>openPair(...new Set([...pins,...board.rows.map(r=>r.component)]));

// The map and list share filters. Marker positions stay fixed as the selection changes.
function sizeMatch(d){
  const k=byId("scale-data").value;
  return !k || finite(d.rows) && (d.rows<10000?"s":d.rows<50000?"m":"l")===k;
}
function drawMap(group,focus) {
  const node=byId("map"), info=byId("data-totals");node.replaceChildren();info.replaceChildren();
  byId("data-export").disabled=!group.length;byId("data-export").onclick=()=>download("catalogue",group,"csv");
  const yKey=byId("map-y").value, feature=d=>yKey==="fields"?d.fields?.length:d.structured;
  const valid=d=>d.rows>0&&finite(feature(d)), all=catalogue.filter(valid), rows=group.filter(valid);
  if(!rows.length){note(node,group.length?"Field counts unavailable.":"No datasets selected.");return;}
  html("p","FILTERED CATALOGUE",info,"eyebrow");
  html("strong",group.every(d=>finite(d.rows)) ? integer(group.reduce((s,d)=>s+d.rows,0))+" rows" : group.length+" datasets",info);
  for(const task of distinct(catalogue.map(x=>x.task))) {
    const b=action(info,asText(task),()=>{byId("task").value=byId("task").value===task?"":task;drawCatalogue();},"task-key");
    b.setAttribute("aria-pressed",String(byId("task").value===task));b.style.setProperty("--task",taskColor(task));
    html("b",String(group.filter(d=>d.task===task).length),b);
  }
  const W=Math.max(255,Math.round(node.getBoundingClientRect().width)), H=188;
  const svg=el("svg",{viewBox:"0 0 "+W+" "+H,role:"group","aria-label":"Source rows against field count"},node);
  const xs=extent(all.map(d=>Math.log10(d.rows)),.09);
  const x=scale(...xs,32,W-20),hi=Math.max(1,...all.map(feature)),y=scale(0,hi,151,14);
  for(const n of ticks(0,hi,4).filter(Number.isInteger)){
    el("line",{x1:32,x2:W-20,y1:y(n),y2:y(n),class:"grid"},svg);
    el("text",{x:23,y:y(n)+4,"text-anchor":"end",class:"tick"},svg,n);
  }
  for(const n of ticks(...xs,W<420?3:6)){
    el("text",{x:x(n),y:169,"text-anchor":"middle",class:"tick"},svg,Intl.NumberFormat("en",{notation:"compact",maximumSignificantDigits:2}).format(10**n));
  }
  el("text",{x:W/2,y:186,"text-anchor":"middle",class:"tick"},svg,"Source rows · log scale");
  const readout=html("div",undefined,node,"map-caption");
  const describe=d=>dataName(d.id)+" · "+integer(d.rows)+" rows · "+integer(feature(d))+(yKey==="fields"?" text":" structured")+" fields";
  readout.textContent=describe(focus);
  for(const d of rows.slice().sort((a,b)=>Number(a===focus)-Number(b===focus))) {
    const g=el("g",{},svg);
    enableMark(g,describe(d),()=>{
      activeDataset=d.id;drawCatalogue();
      const selected=byId("dataset-list").querySelector('[aria-pressed=true]');
      if(selected) {byId("dataset-list").scrollTop+=selected.getBoundingClientRect().top-byId("dataset-list").getBoundingClientRect().top;selected.focus({preventScroll:true});}
    });
    g.onfocus=g.onmouseenter=()=>{readout.textContent=describe(d);};
    g.onblur=g.onmouseleave=()=>{readout.textContent=describe(focus);};
    const cx=x(Math.log10(d.rows)), y0=y(feature(d));
    const peers=rows.filter(q=>Math.abs(x(Math.log10(q.rows))-cx)<13 && feature(q)===feature(d));
    const cy=y0+14*(peers.indexOf(d)-(peers.length-1)/2);
    if(cy!==y0)el("line",{x1:cx,x2:cx,y1:y0,y2:cy,stroke:"var(--muted)"},g);
    if(d===focus)el("circle",{cx,cy,r:10,fill:"none",stroke:"var(--fg)","stroke-width":1.5},g);
    el("circle",{cx,cy,r:6,fill:taskColor(d.task),stroke:"var(--bg)","stroke-width":1.2},g);
  }
}

// Shortcuts expose the most interpretable slices without hiding the full record schema.
const examples=[
  ["Binary + macro AUC","A1","profile","joint","classification_auc"],
  ["Regression ρ","A1","profile","joint","regression_spearman"],
  ["Confidence","A1","profile","joint","mean_top_probability"],
  ["Entropy","A1","profile","joint","mean_normalized_entropy"],
  ["Calibration","A1","calibration","joint","ece"],
  ["Meaning","A2","meaning_swap","all_requests","meaning_following_rate"],
  ["Rewording","A2","stability/wording","joint","excess_tv"],
  ["Answer order","A2","stability/option_order","joint","excess_tv"],
  ["Field order","A2","stability/field_order","joint","excess_tv"],
  ["Embedding geometry","A3","geometry/e5_large_v2",null,"spearman"]
];
function explainMeasure(key) {
  return METRIC_GUIDES[key] || ({
    mean_top_probability:"Average probability of the most likely answer. A model can be confident and still be wrong.",
    mean_normalized_entropy:"How dispersed is the probability distribution? Zero means all mass is on one answer. One means the options are equally likely.",
    classification_auc:"How well do the model’s answers separate classes? ROC AUC is 0.5 for chance ordering and 1 for perfect ordering.",
    regression_spearman:"Rank correlation between the expected answer level and the observed target. It ranges from −1 to 1.",
    excess_tv:axisInfo.stability.replace("rewording a question","the intervention"),
    meaning_following_rate:axisInfo.validity+" Uninformative reversals remain blank.",
    ece:axisInfo.calibration,
    spearman:"Rank correlation between pairwise distances. Values near 1 indicate similar ordering of pairs.",
    neighbour_overlap:"Fraction of nearby examples shared between decision features and the selected embedding."
  })[key];
}
function selectPanel(p,c="",d="") {
  byId("panel-study").value=p.evaluation;resetArms();
  byId("panel-arm").value=panelArm(p);resetMetrics();byId("panel-metric").value=p.metric;
  byId("panel-task").value="";byId("panel-model").value=c;byId("panel-focus").value=d;
  byId("panel-order").value="";navigate("patterns");
}
for(const [title,phase,arm,variant,metric] of examples){
  const p=panels.find(x=>x.evaluation===phase&&x.arm===arm&&x.variant===variant&&x.metric===metric);
  if(p)action(byId("presets"),title,()=>switchPanel(p)).testPanel=p;
}
function resetPanel(){
  const p=panels.find(x=>x.arm==="profile"&&x.variant==="joint"&&x.metric==="mean_normalized_entropy")||panels[0];
  if(p)selectPanel(p);
}
byId("panel-clear").onclick=resetPanel;
for(const k of ["panel-order","panel-focus"])byId(k).onchange=drawPatterns;
function sortPanel(c) {
  const box=byId("panel-order"), key="desc/"+c;
  box.value=box.value===key?"asc/"+c:key;drawPatterns();
  byId("panel-table").querySelector('th[aria-sort]:not([aria-sort="none"]) button')?.focus({preventScroll:true});
}
for(const c of observed)for(const d of ["asc","desc"])
  option("panel-order",d+"/"+c,label(c)+(d==="asc"?" ↑":" ↓"));
function orderPanel(cells,names) {
  const key=byId("panel-order").value;
  const rows=new Map();
  for(const [model,d,v] of cells){
    if(!rows.has(d))rows.set(d,new Map());
    rows.get(d).set(model,v);
  }
  function stat(d) {
    const vals=[...rows.get(d).values()].filter(finite);
    if(key!=="rows" && key && !vals.length)return -Infinity;
    if(key.includes("/")){
      const value=rows.get(d).get(key.slice(key.indexOf("/")+1));
      return finite(value) ? (key.startsWith("desc")?1:-1)*value : -Infinity;
    }
    if(key==="top")return Math.max(...vals);
    if(key==="bottom")return -Math.min(...vals);
    if(key==="range")return Math.max(...vals)-Math.min(...vals);
    if(key==="rows")return names.get(d)?.rows||0;
    return 0;
  }
  return [...rows.keys()].sort((a,b)=>stat(b)-stat(a)||dataName(a).localeCompare(dataName(b)));
}
const dialog=html("dialog",undefined,document.body);
dialog.id="cell-info";dialog.setAttribute("aria-label","Measurement detail");
function openCell(c,d,metric,v,p) {
  dialog.replaceChildren();action(dialog,"Close ×",()=>dialog.close(),"close");
  html("p","DATASET MEASUREMENT",dialog,"eyebrow");
  html("h2",dataName(d),dialog);html("p",label(c),dialog);
  const number=html("div",undefined,dialog,"big-result");
  html("b",v==null?"—":String(v),number);html("span",metric,number);
  const check=D.a2_checks.find(r=>r.component===c&&r.dataset===d);
  if(p){
    html("p",[p.evaluation,asText(p.arm),asText(p.variant)].filter(Boolean).join("  /  "),dialog);
    const interval=D.metric_intervals.find(r=>r.component===c && r.dataset===d && r.metric===p.metric &&
      r.evaluation===p.evaluation && r.arm===p.arm && r.variant===p.variant);
    if(finite(interval?.lower)&&finite(interval.upper))
      html("p",pct(interval.level)+" interval · "+fmt(interval.lower,4)+" to "+fmt(interval.upper,4)+" · unit of resampling: "+asText(interval.unit),dialog);
    if(p.evaluation==="A2" && check){
      if(p.arm==="meaning_swap" && finite(check.measured))
        html("p",integer(check.informative_requests)+" of "+integer(check.measured)+" requests had a distinguishable reversal. A rate is undefined if none qualify.",dialog);
      if(check.archive_above_tolerance>0)
        html("p",integer(check.archive_above_tolerance)+" replay differences exceeded tolerance. Paired effects compare against the original from the same run.",dialog,"note");
    }
  }
  const tools=html("div",undefined,dialog,"tools");
  action(tools,"View model",()=>{dialog.close();openProfile(c);});
  action(tools,"View dataset",()=>{dialog.close();openData(d);});
  if(p && panels.includes(p))action(tools,"Compare on this dataset",()=>{dialog.close();selectPanel(p,"",d);});
  dialog.showModal();
}
function resetMatrix(){
  for(const key of ["matrix-model","matrix-task","dataset-focus","dataset-measure"])byId(key).selectedIndex=0;
}
function openMatrix(metric,c="",d="") {
  resetMatrix();byId("dataset-measure").value=metric;byId("matrix-model").value=c;
  byId("dataset-focus").value=d;navigate("datasets");
}
for(const id of ["matrix-task","duel-task"])
  for(const key of distinct(catalogue.map(x=>x.task)))option(id,key,asText(key));
for(const c of observed)for(const id of ["matrix-model","duel-a","duel-b","gain-model"]) option(id,c,label(c));
for(const k of ["matrix-model","matrix-task"])byId(k).onchange=drawDatasets;
byId("matrix-reset").onclick=()=>{resetMatrix();drawDatasets();};
function matrixDetail(measure,c,d) {
  const desc=axes.get(c+"|"+measure)?.source;
  return panels.find(p=>[p.evaluation,p.arm,p.variant||"-",p.metric].join("/")===desc && p.cells.some(r=>r[0]===c&&r[1]===d));
}
function drawMatrix() {
  const box=byId("dataset-body"),info=byId("matrix-detail");
  box.replaceChildren();info.replaceChildren();
  const k=byId("dataset-measure").value, m=byId("matrix-model").value, task=byId("matrix-task").value,d=byId("dataset-focus").value;
  const all=D.site_per_dataset.filter(r=>r.measure===k);
  const rows=all.filter(r=>(!d||d===r.dataset)&&(!task||datasetIndex.get(r.dataset)?.task===task)&&(!m||m===r.component));
  wireFiles("matrix",rows);
  const centre=new Map(distinct(all.map(r=>r.dataset)).map(d=>{
    const values=all.filter(r=>r.dataset===d&&finite(r.value)).map(r=>r.value).sort((a,b)=>a-b);
    const mid=answerMedian(values);
    return [d,[mid,Math.max(...values.map(v=>Math.abs(v-mid)))]];
  }));
  const complete=rows.filter(r=>finite(r.value)).length;
  byId("matrix-caption").textContent=(axisInfo[k]||"")+" "+complete+" of "+rows.length+" selected cells measured. Teal beats the dataset median and amber falls below it, accounting for the preferred direction. Intensity shows distance from the median within each dataset. A dash means no estimate.";
  if(!rows.length){
    const tasks=distinct(all.map(r=>datasetIndex.get(r.dataset)?.task)).map(asText);
    note(box,"No score for that selection. "+(tasks.length?"Eligible tasks include "+tasks.join(", ")+".":""));
    action(box,"Show all eligible tasks",()=>openMatrix(k));
    return;
  }
  const index=new Map(rows.map(r=>[r.dataset+"|"+r.component,r.value]));
  const models=distinct(rows.map(r=>r.component));
  const datasets=distinct(rows.map(r=>r.dataset));
  const cell=(d,c)=>index.get(d+"|"+c);
  info.textContent="Select a value to inspect the measurement. Select a model heading to sort.";
  sortableTable(box,datasets,[
    {name:"Dataset",value:dataName,build:(td,d)=>action(td,dataName(d),()=>openData(d),"text-link")},
    ...models.map(c=>({name:label(c),hint:label(c),value:d=>cell(d,c),build:(td,d)=>{
      const v=cell(d,c), title=label(c)+" · "+dataName(d)+" · "+caption(k);
      const b=action(td,finite(v)?fmt(v,4):"—",()=>openCell(c,d,caption(k),v,matrixDetail(k,c,d)||
        (k==="validity"?{evaluation:"A2",arm:"meaning_swap",variant:"all_requests",metric:"meaning_following_rate"}:null)));
      b.title=title+" · "+(finite(v)?v:"No estimate");
      b.setAttribute("aria-label",b.title);
      b.onfocus=b.onmouseenter=()=>{info.textContent=b.title;};
      if(finite(v)){
        const [median,radius]=centre.get(d), diff=(v-median)*(MEASURES[k]?.better==="lower"?-1:1);
        b.title+=" · dataset median "+fmt(median,4);b.setAttribute("aria-label",b.title);
        b.style.background="color-mix(in srgb,var("+(diff>0?"--teal":"--orange")+") "+(35*Math.abs(diff)/(radius||1))+"%,var(--bg))";
      }
    }}))
  ],0,true);
}
