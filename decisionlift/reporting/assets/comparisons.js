// Paired views always intersect the same dataset identities. No aggregate is fitted here.
const metricPicker=byId("duel-metric");
for(const k of matrixKeys)option("duel-metric",k,caption(k));
if(matrixKeys.includes("stability"))metricPicker.value="stability";
const one=byId("duel-a"),two=byId("duel-b");
function differentModels(changed){
  if(one.value===two.value) {
    const other=changed===two?one:two;
    other.value=observed.find(c=>c!==changed.value)||"";
  }
}
differentModels(one);
function clearPair() {
  for(const key of ["duel-task","duel-order","duel-show"])byId(key).selectedIndex=0;
}
function openPair(a,b) {
  one.value=a||observed[0]||"";two.value=b||observed[1]||"";differentModels(one);
  clearPair();navigate("duel");
}
byId("swap").onclick=()=>{[one.value,two.value]=[two.value,one.value];drawDuel();};
byId("pair-reset").onclick=()=>{clearPair();drawDuel();};
for(const id of ["duel-a","duel-b","duel-metric","duel-show","duel-order","duel-task"])
  byId(id).onchange=e=>{differentModels(e.target);drawDuel();};

function pairedDifference(row,a){
  if(!row)return null;
  const swap=row.component_a!==a;
  const flip=v=>finite(v)?(swap?-v:v):null;
  return {delta:flip(row.difference),lo:flip(swap?row.ci_high:row.ci_low),hi:flip(swap?row.ci_low:row.ci_high)};
}
function drawDuel(){
  const target=byId("duel-chart"),info=byId("duel-info");target.replaceChildren();info.replaceChildren();
  const a=one.value,b=two.value,k=metricPicker.value,task=byId("duel-task").value,filter=byId("duel-show").value;
  const byData=new Map(),direction=MEASURES[k]?.better==="higher"?1:-1;
  for(const r of D.site_per_dataset){
    if(r.measure!==k || ![a,b].includes(r.component) || task && datasetIndex.get(r.dataset)?.task!==task)continue;
    if(!byData.has(r.dataset))byData.set(r.dataset,new Map());
    byData.get(r.dataset).set(r.component,r.value);
  }
  const paired=[],missing=[];
  for(const [dataset,map] of byData){
    const x=map.get(a),y=map.get(b);
    if(!finite(x)||!finite(y)){missing.push(dataset);continue;}
    const delta=x-y;
    paired.push({dataset,measure:k,component_a:a,component_b:b,value_a:x,value_b:y,difference:delta,
      ahead:delta===0?"tie":delta*direction>0?"a":"b"});
  }
  const order=byId("duel-order").value;
  const sortValue=r=>order==="name"?0:order==="gap"?Math.abs(r.difference):direction*(order==="a"?1:-1)*r.difference;
  const rows=paired.filter(r=>!filter||r.ahead===filter).sort((x,y)=>sortValue(y)-sortValue(x)||dataName(x.dataset).localeCompare(dataName(y.dataset)));
  byId("pair-count").textContent=rows.length+" shown · "+paired.length+" paired · "+missing.length+" unpaired";
  wireFiles("pair",rows);
  if(!paired.length){note(target,"No matching measurements for both models. Try another task or measure.");return;}
  const counts=html("div",undefined,info,"pair-key");
  for(const [key,text] of [["a",label(a)],["tie","Ties"],["b",label(b)]]){
    const n=paired.filter(r=>r.ahead===key).length;
    const btn=action(counts,undefined,()=>{byId("duel-show").value=filter===key?"":key;drawDuel();},key);
    btn.setAttribute("aria-pressed",String(key===filter));
    html("b",integer(n),btn);html("span",key==="tie"?text:text+" ahead",btn);
  }
  const guide=html("div",undefined,info,"guide");
  guide.textContent=preferredDirection(k)+". Each row shows the first value minus the second. Counts describe the chosen tasks before filtering outcomes. Small gaps may reflect noise.";
  const match=D.model_differences.find(r=>r.measure===k&&
    ((r.component_a===a&&r.component_b===b)||(r.component_b===a&&r.component_a===b)));
  const diff=pairedDifference(match,a);
  if(!task && !filter && finite(diff?.delta) && match.datasets===paired.length) {
    const level=D.confidence_levels?.[k==="utility"?"utility":"behaviour"]??.95;
    html("p","Across "+match.datasets+" datasets  ·  mean difference "+signed(diff.delta)+
      (finite(diff.lo)&&finite(diff.hi)?"  ·  "+pct(level)+" bootstrap interval ["+signed(diff.lo)+", "+signed(diff.hi)+"]":""),info,"callout");
  } else if(!task && !filter) {
    html("p","Descriptive comparison only. A complete paired estimate is unavailable for this measure.",info,"callout");
  }
  const summary=info.querySelector(".callout");
  if(summary)info.prepend(summary);
  if(missing.length) {
    const list=html("details",undefined,info);html("summary",missing.length+" datasets without a measurable pair",list);
    for(const d of missing)action(list,dataName(d),()=>openMatrix(k,"",d),"text-link");
  }
  if(!rows.length){note(target,"No pair has this outcome. Choose All outcomes to return.");return;}
  const {lo,hi}=pairExtent(paired);
  const position=v=>100*(v-lo)/(hi-lo||1);
  const header=html("div",undefined,target,"duel-row pair-head");
  for(const title of ["Dataset",label(a),fmt(lo,3)+"  —  "+fmt(hi,3),label(b),"Δ (1 − 2)"])html("b",title,header);
  for(const r of rows) {
    const line=action(target,undefined,()=>openMatrix(k,"",r.dataset),"duel-row");
    const {value_a:x,value_b:y}=r;
    line.title=dataName(r.dataset)+" · "+label(a)+" "+x+" · "+label(b)+" "+y+" · open dataset measurements";
    html("span",dataName(r.dataset),line);html("b",fmt(x,4),line,"a");
    const track=html("span",undefined,line,"connector");
    const bar=html("i",undefined,track);bar.style.left=position(Math.min(x,y))+"%";bar.style.width=Math.abs(position(x)-position(y))+"%";
    html("i",undefined,track,"first").style.left=position(x)+"%";html("i",undefined,track,"second").style.left=position(y)+"%";
    html("b",fmt(y,4),line,"b");html("strong",signed(x-y),line,r.ahead);
  }
}
function pairExtent(rows) {
  const values=rows.flatMap(r=>[r.value_a,r.value_b]);
  const [lo,hi]=extent(values,.04);return {lo,hi};
}
function linkedProfile() {
  drawProfile();
  const tools=byId("profile-actions");tools.replaceChildren();
  const c=byId("profile-model").value;
  if(observed.includes(c)){
    action(tools,"Compare this model →",()=>openPair(c,observed.find(m=>m!==c)),"primary");
    action(tools,"Inspect datasets",()=>openMatrix(matrixKeys.includes("stability")?"stability":matrixKeys[0],c));
    if(panels.length)action(tools,"Explore responses",()=>selectPanel(panels.find(p=>p.arm==="profile"&&p.metric==="mean_top_probability")||panels[0],c));
  }
  const cost=D.cost.find(r=>r.component===c);
  if(cost)html("span",[finite(cost.requests)?integer(cost.requests)+" requests":"",cost.hardware?.toUpperCase(),
    finite(cost.gpu_seconds)?fmt(cost.gpu_seconds/3600,1)+" GPU hours":""].filter(Boolean).join("  ·  "),tools,"guide");
}

// Derive this optional sensitivity view once, before applying display filters.
// A missing participant, unmatched control or zero range leaves the cell unscored.
function relativeGains(rows,roster) {
  const pool=new Set(roster), blocks=new Map();
  for(const r of rows){
    if(!pool.has(r.component))continue;
    const key=JSON.stringify([r.dataset,r.predictor]);
    if(!blocks.has(key))blocks.set(key,[]);
    blocks.get(key).push(r);
  }
  const values=new Map();
  for(const block of blocks.values()){
    if(pool.size<2 || block.length!==pool.size || new Set(block.map(r=>r.component)).size!==pool.size ||
       block.some(r=>!finite(r.gain)||!finite(r.raw_gain)||!finite(r.baseline)||r.baseline!==block[0].baseline))continue;
    const gains=block.map(r=>r.raw_gain);
    const lo=Math.min(...gains),hi=Math.max(...gains);
    if(hi>lo)for(const r of block)values.set(r,(r.raw_gain-lo)/(hi-lo));
  }
  return rows.map(r=>({...r,relative:values.get(r)??null}));
}
const ranked=D.leaderboard.filter(r=>finite(r.utility)).map(r=>r.component);
const sensitivity=D.paired_gains.every(r=>Object.hasOwn(r,"relative"))?D.paired_gains:relativeGains(D.paired_gains,ranked);
function drawGainView() {
  const body=byId("paired-view");body.replaceChildren();
  const unavailable=!sensitivity.length;
  for(const node of document.querySelectorAll("#predictors .tools,#predictors .controls"))node.hidden=unavailable;
  if(unavailable){
    byId("gain-guide").textContent="The current snapshot contains no paired gains. This view will open when the first reviewed predictions arrive.";
    note(body,"Each predictor uses the same test folds for the baseline and augmented runs. Each displayed pair will include the two scores, the raw change and the share of headroom.");
    action(body,"Try the scoring example →",()=>{navigate("leaderboard");byId("base").focus();},"primary");
    return;
  }
  const k=byId("gain-scale").value;
  const guides={relative:"Exploratory only. Within a dataset and predictor, the lowest raw change among ranked models is 0 and the highest is 1. Filters keep the full release roster fixed. Even 1 can mean a loss. Check the raw change. No scaling for missing participants, tied ranges or insufficient headroom. New participants can change earlier models’ relative scores.",
    raw_gain:"Raw change equals the score with decisions minus the baseline. Compare changes within a task. Scores use different metrics across tasks.",
    gain:"Share of room for improvement used. A value of 0.1 means the model closed 10% of the gap to a perfect score. Negative values mean performance fell."};
  byId("gain-guide").textContent=guides[k];
  const sign=byId("gain-sign").value;
  const rows=sensitivity.filter(r=>[["predictor","predictor"],["gain-dataset","dataset"],["gain-model","component"]]
    .every(([id,f])=>!byId(id).value||r[f]===byId(id).value) && (!sign||finite(r.raw_gain)&&(sign==="gain"?r.raw_gain>0:r.raw_gain<0)));
  if(!rows.length){note(body,"No paired results for this selection in this snapshot. Missing comparisons receive no score.");return;}
  const tools=html("div",undefined,body,"tools");
  for(const ext of ["csv","json"])action(tools,ext.toUpperCase()+" ↓",()=>download("gains",rows,ext));
  html("span",rows.filter(r=>finite(r[k])).length+" of "+rows.length+" pairs with a value at this scale",tools,"guide");
  const limit=Math.max(.0000001,...rows.filter(r=>finite(r[k])).map(r=>Math.abs(r[k])));
  const title={relative:"Relative · experimental",raw_gain:"Raw change",gain:"Share of headroom"}[k];
  const names={component:"Decision model",dataset:"Dataset",predictor:"Predictor",score:"With decisions",baseline:"Baseline",raw_gain:"Raw gain"};
  if(k==="raw_gain")delete names.raw_gain;
  sortableTable(html("div",undefined,body,"scroll"),rows,[
    {name:title,value:r=>r[k],build:(td,r)=>{
      const v=r[k];if(!finite(v)){td.textContent="—";return;}
      const b=action(td,fmt(v,4),()=>openProfile(r.component),"gain-bar");
      b.style.setProperty("--width",Math.abs(v)/limit*50+"%");if(v<0)b.classList.add("negative");
    }},
    ...Object.keys(names).map(f=>({name:names[f],value:r=>r[f],
      display:r=> f==="component"?label(r[f]):f==="dataset"?dataName(r[f]):f==="predictor"?D.predictor_labels[r[f]]||r[f]:fmt(r[f],4)}))],0,false);
}
for(const id of ["predictor","gain-dataset","gain-scale","gain-model","gain-sign"])byId(id).onchange=drawGainView;
function showExample(){
  const baseline=Math.round(100*Number(byId("base").value)),enhanced=Math.round(100*Number(byId("plus").value));
  byId("base-out").value=fmt(baseline/100,2);byId("plus-out").value=fmt(enhanced/100,2);
  const change=enhanced-baseline;
  byId("example").replaceChildren();
  html("b",signed(change/100,2)+" raw change",byId("example"));
  html("strong",baseline>98?"Raw only":pct(change/(100-baseline)),byId("example"));
  html("span",baseline>98?"Less than 0.02 headroom":"of the original gap to 1.00",byId("example"));
}
byId("base").oninput=byId("plus").oninput=showExample;showExample();
