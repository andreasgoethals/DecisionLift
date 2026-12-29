// The page is self-contained. Only explicit outbound links leave this document.
const root=byId("content"), catalogue=D.datasets, meta=new Map(catalogue.map(d=>[d.id,d]));
const dataName=id=>meta.get(id)?.name||id;
const learner=id=>D.predictor_labels[id]||asText(id);
const taskNames={binary_classification:"Binary",multiclass_classification:"Multiclass",regression:"Regression"};
const taskMetric=t=>({binary_classification:"ROC AUC",multiclass_classification:"Macro AUC",regression:"R²"})[t]||asText(t);
const taskLabel=t=>taskNames[t]||asText(t);
const scoreByModel=new Map(D.leaderboard.map(r=>[r.component,r]));
const axisRow=(model,key)=>D.behaviour.find(r=>r.component===model&&r.axis===key);
const gpuTime=D.cost_metric==="gpu_seconds_per_1000_requests";
const costRows=D.cost.filter(r=>r.kind==="decision"&&finite(r[D.cost_metric]));
function deviceName(value){
  const device=(value||"").trim().toUpperCase();
  return device==="UNKNOWN"||device==="UNRECORDED"||device.includes(",")?"":device;
}
const hardware=[...new Set(costRows.map(r=>deviceName(r.hardware)))].sort();
const mixedTime=gpuTime&&costRows.length>0&&(hardware.length!==1||!hardware[0]);
const costName=gpuTime?"Allocated GPU seconds per 1,000 distinct requests":(D.cost_metric||"Cost").replaceAll("_"," ");
const preds=D.headline.strong_predictors?.length?D.headline.strong_predictors:distinct(D.paired_gains.map(r=>r.predictor));
const conf=key=>fmt(100*(D.confidence_levels?.[key==="utility"?"utility":"behaviour"]??.95),0)+"%";
const pct=(v,n=1)=>finite(v)?fmt(100*v,n)+"%":"—";
const delta=(v,n=3)=>finite(v)?(v>0?"+":"")+fmt(v,n):"—";
const ordinary=v=>finite(v)?fmt(v):"—";
const count=(n,unit)=>integer(n)+" "+unit+(n===1?"":"s");
const models=COMPONENTS.filter(c=>D.behaviour.some(r=>r.component===c&&(finite(r.value)||finite(r.observed_value)))||
  D.leaderboard.some(r=>r.component===c&&(finite(r.utility)||finite(r.observed_utility)||
    finite(r.a3_similarity)||r.datasets>0))||
  D.cost.some(r=>r.kind==="decision"&&r.component===c&&finite(r[D.cost_metric])));
const baseOrder=[...models].sort((a,b)=>(scoreByModel.get(b)?.utility??-Infinity)-(scoreByModel.get(a)?.utility??-Infinity));
const fields={
  utility:["Gap closed","Share of the gap from the baseline score to 1 that the new features close. Higher is better."],
  cost:[gpuTime?"Extraction time":"Extraction cost",costName+". Whole extraction jobs include model loading and I/O. Predictor training is separate."],
  binary_auc:["Binary AUC","How often does the model give a positive case a higher score than a negative one? Chance is 0.5."],
  multiclass_auc:["Multiclass AUC","How well does each answer distinguish its class from all others? We average ROC AUC equally across classes."],
  regression_rho:["Outcome order","Do the answers put larger outcomes above smaller ones? Spearman correlation ranges from −1 to 1."],
  calibration:["Calibration error","How far is confidence from observed accuracy? Expected calibration error is smaller when they agree."],
  validity:["Meaning followed","When we reverse what the options mean, does the answer follow their meaning? The meaning-following rate uses only informative reversals."],
  stability:["Rewording","How much do answer probabilities move after a paraphrase, beyond an unchanged replay? Lower means less change."],
  field_order:["Field order","Reorder text fields and measure the extra probability movement beyond replay. Only tables with multiple fields qualify."],
  option_order:["Option order","Reorder answer options, align their meanings and measure movement beyond replay. This check uses multiclass tasks."],
  a3_similarity:["Text–answer alignment","We rank pairs of texts by how far apart they are, once using an encoder and once using the decision model’s probabilities. A larger Spearman ρ means more agreement between those two rankings."]
};
const extraScores={
  b3_auc:["Δ AUC","Change in classification AUC from adding answers to fine-tuned E5-small embeddings.","classification"],
  b3_r2:["Δ R²","Change in regression R² from adding answers to fine-tuned E5-small embeddings.","regression"]
};
const afterTuning=new Map((D.after_tuning||[]).map(r=>[r.component,r]));
const titleOf=k=>fields[k]?.[0]||extraScores[k]?.[0]||MEASURES[k]?.name||asText(k);
const helpOf=k=>fields[k]?.[1]||extraScores[k]?.[1]||MEASURES[k]?.name||asText(k);
const lower=k=>MEASURES[k]?.better==="lower";
const val=(c,k)=>extraScores[k]?afterTuning.get(c)?.[extraScores[k][2]]:
  k==="a3_similarity"?scoreByModel.get(c)?.[k]:MEASURES[k]?.values[c];
const showVal=(v,k)=>!finite(v)?"—":k==="utility"||k==="validity"?pct(v):k==="cost"?fmt(v,1):extraScores[k]?delta(v,4):fmt(v);
const tuningKeys=Object.keys(extraScores).filter(k=>models.some(c=>finite(val(c,k))));
const referenceRoster=Object.entries(D.answer_reporting?.reference||{});
const fixedModels=referenceRoster.length?
  (referenceRoster.every(([id,rev])=>D.models.some(r=>r.kind==="decision"&&r.component===id&&r.revision===rev))?
    referenceRoster.map(([id])=>id):[]):models;
const scoreKeys=[...new Set([...Object.keys(fields),...Object.keys(MEASURES)])]
  .filter(k=>(k!=="cost"||!mixedTime)&&models.some(c=>finite(val(c,k))));
const node=(box,cls="")=>html("div",undefined,box,cls);
function button(box,text,click,cls=""){
  const b=html("button",text,box,cls);b.type="button";b.onclick=click;return b;
}
function more(box,title){
  const block=html("details",undefined,box,"fold");
  html("summary",title,block);return block;
}
function heading(box,tag,title,help){
  const row=node(box,"heading"),left=node(row);if(tag)html("div",tag,left,"kicker");
  html("h2",title,left);if(help)html("p",help,left);return row;
}
function choose(box,id,name,values,value,change){
  const field=html("label",name,box),select=html("select",undefined,field);
  select.id=id;
  for(const [key,title] of values)option(id,key,title);
  select.value=value;
  select.onchange=()=>change(select.value);
  return select;
}
const entries=(list,caption)=>list.map(k=>[k,caption(k)]);
function segment(box,name,choices,active,change){
  const set=node(box,"segment");set.role="group";set.setAttribute("aria-label",name);
  for(const [k,t] of choices){
    const b=button(set,t,()=>change(k));b.setAttribute("aria-pressed",k===active);
    b.dataset.control=name+"-"+k;
  }
}
function query(box,id,name,value,onSearch){
  const lab=html("label",name,box),input=html("input",undefined,lab);input.type="search";input.id=id;
  input.autocomplete="off";input.value=value??"";input.placeholder="Search…";input.maxLength=100;
  input.oninput=()=>onSearch(input.value);return input;
}
function exportRows(box,rows,name){
  if(rows.length)button(box,"CSV ↓",()=>download(name,rows,"csv"),"link").setAttribute("aria-label","Download this selection as CSV");
}
function table(box,headers,rows,describe,cls=""){
  const wrap=node(box,"sheet "+cls),t=html("table",undefined,wrap);
  const head=html("tr",undefined,html("thead",undefined,t));
  for(const col of headers){
    const h=html("th",undefined,head);h.scope="col";if(typeof col==="function")col(h);else h.textContent=col;
  }
  const body=html("tbody",undefined,t);
  rows.forEach((r,i)=>{
    const line=html("tr",undefined,body);
    describe(r,i).forEach(item=>{
      const cell=html("td",undefined,line);
      cell.dataset.heading=head.children[cell.cellIndex].textContent.replace("Linear/logistic","Linear").replace("Causilo 1.5","Causilo").replace("TabPFN-3.5","TabPFN");
      if(typeof item==="function")item(cell,line);else cell.textContent=item??"—";
    });
  });
  if(!rows.length)html("p","No measurements match this selection.",wrap,"note");
  return wrap;
}
function modelButton(c){
  return cell=>button(cell,label(c),()=>openProfile(c),"name").title=fullLabel(c)+" · open model profile";
}
function loadLabel(k,keys,def){return keys.includes(state[k])?state[k]:def??keys[0];}
function rankOf(rows,key,lo){
  return rankColumn(rows.map(r=>[r.id,r[key]]),lo);
}
function profileDifferences(box,rows,c){
  if(!rows.length)return;
  html("h3","Paired comparison",box);
  const ids=distinct(rows.map(r=>r.other)),controls=node(box,"controls"),dest=node(box);
  const update=other=>{
    dest.replaceChildren();
    html("p",label(c)+" minus "+label(other)+". An interval crossing zero leaves the direction uncertain.",dest);
    table(dest,["Measure","Difference","Paired interval","Tasks"],rows.filter(d=>d.other===other),
      r=>{
        const points=r.measure==="utility"||r.measure==="validity";
        const difference=points&&finite(r.difference)?delta(r.difference*100,1)+" pp":delta(r.difference);
        const interval=points&&finite(r.low)&&finite(r.high)
          ?conf(r.measure)+" ["+delta(100*r.low,1)+", "+delta(100*r.high,1)+"] pp":r.interval;
        return [titleOf(r.measure),difference,interval,r.datasets];
      });
    if(rows.some(r=>r.other===other&&["utility","validity"].includes(r.measure)))
      html("small","pp means percentage points.",dest);
  };
  const id=baseOrder.find(x=>ids.includes(x))||ids[0];
  choose(controls,"other-model","Compare with",entries(ids,label),id,update);
  update(id);
}
for(const c of models)option("profile-model",c,label(c));
function renderProfile(){
  drawProfile();
  const id=byId("profile-model").value,alignment=val(id,"a3_similarity");
  if(finite(alignment)){
    const row=node(byId("profile-body"),"profile-axis");
    html("b","Text–answer alignment · A3",row);
    html("p","Spearman ρ = "+fmt(alignment)+". Similarity to the reference encoders has no preferred direction.",row);
  }
}
byId("profile-model").onchange=renderProfile;
function openProfile(c){
  byId("profile-model").value=c;byId("profile").showModal();renderProfile();
}
function selectDataset(box,id,keys,cur,fn,all=true){
  choose(box,id,"Dataset",[...(all?[["","All applicable datasets"]]:[]),...entries(keys,dataName)],cur,fn);
}
function textMatch(items,term){return !term||items.join(" ").toLowerCase().includes(term.trim().toLowerCase());}
function mean(values){return values.length&&values.every(finite)?values.reduce((a,b)=>a+b,0)/values.length:null;}
function median(values){
  const x=values.filter(finite).sort((a,b)=>a-b),mid=Math.floor(x.length/2);
  return !x.length?null:x.length%2?x[mid]:(x[mid-1]+x[mid])/2;
}
function strip(box,v,lo,hi,ci=[],tone="var(--accent)"){
  const rail=node(box,"rail"),at=x=>100*(x-lo)/(hi-lo||1)+"%";
  if(lo<0&&hi>0)node(rail,"zero").style.left=at(0);
  if(!finite(v))return;
  rail.style.setProperty("--tone",tone);
  if(ci.length===2&&ci.every(finite)){
    const line=node(rail,"interval");line.style.left=at(ci[0]);line.style.width=at(lo+ci[1]-ci[0]);
  }
  node(rail,"point").style.left=at(v);
}

// Dataset names are needed even when just one prepared file is downloadable.
setupFilePicker();
