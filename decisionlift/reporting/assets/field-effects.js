// Match a separate-field fit to its own refit. Never include a joint prompt here.
function matchedFieldEffects(rows,sets,predictors,roster){
  const key=r=>JSON.stringify([r.dataset,r.predictor,r.component,r.metric]);
  const all=new Map(),dropped=new Map();
  for(const r of rows){
    if(r.kind!=="decision")continue;
    const full=r.evaluation==="B1"&&r.arm==="non_text_plus_per_column"&&!r.variant;
    if(!full&&(r.evaluation!=="B6"||r.arm!=="non_text_plus_per_column_without_one_text"))continue;
    const matches=full?all:dropped,k=full?key(r):key(r)+"/"+r.variant;
    matches.set(k,matches.has(k)||r.status!=="ok"||!finite(r.value)?null:r.value);
  }
  if(!dropped.size||!roster.length||!predictors.length)return [];
  const out=[];
  for(const {id,fields,task} of sets){
    const metric={binary_classification:"roc_auc",multiclass_classification:"roc_auc_ovr_macro",regression:"r2"}[task];
    if(!metric||!Array.isArray(fields)||fields.length<2)continue;
    const panel=[];
    for(const [index,field] of fields.entries()){
      for(const predictor of predictors){
        const changes=roster.map(component=>{
          const k=key({dataset:id,predictor,component,metric});
          const a=all.get(k),b=dropped.get(k+"/without_text_"+index);
          return finite(a)&&finite(b)?a-b:null;
        });
        if(changes.every(finite))panel.push({dataset:id,field,index,predictor,metric,
          models:roster.length,effect:median(changes)});
      }
    }
    if(panel.length===fields.length*predictors.length)out.push(...panel);
  }
  return out;
}
function leadingFields(rows,predictors){
  const leaders=predictors.map(p=>{
    const col=rows.filter(r=>r.predictor===p);
    const top=Math.max(...col.map(r=>r.effect));
    return col.filter(r=>r.effect===top&&top>0).map(r=>r.index);
  });
  const indices=leaders.map(v=>v.length===1?v[0]:null);
  return {indices,consistent:indices.every(i=>i!==null&&i===indices[0])};
}
const fieldEffects=matchedFieldEffects(D.context_scores||[],catalogue,preds,fixedModels);
function fieldPanel(card,short=false){
  const tasks=distinct(fieldEffects.map(r=>r.dataset));
  if(!tasks.length)return;
  const summary=tasks.map(id=>({id,...leadingFields(fieldEffects.filter(r=>r.dataset===id),preds)}));
  const n=summary.filter(r=>r.consistent).length;
  const header=heading(card,"B6   /   Value of individual text fields","Does the same text field matter to every predictor?");
  const example=summary.find(r=>!r.consistent&&!r.indices.includes(null));
  const d=loadLabel("fieldset",tasks,example?.id||tasks[0]);
  const rows=fieldEffects.filter(r=>r.dataset===d);
  const item=meta.get(d),metric=taskMetric(item.task);
  const {indices}=summary.find(r=>r.id===d);
  const lead=node(card,"field-info");
  const hint=node(lead,"field-count");
  html("strong",n+" / "+tasks.length,hint);
  html("span","multi-field datasets have the same most useful field for all "+preds.length+" predictors.",hint);
  const controls=node(lead,"controls");
  choose(controls,"fields-data","Inspect a dataset",entries(tasks,dataName),d,fieldset=>setState({fieldset}));
  const bound=Math.max(.0001,...rows.map(r=>Math.abs(r.effect)));
  const sheet=node(card,"field-table");
  sheet.style.setProperty("--columns",preds.length);
  const headings=node(sheet,"field-line field-top");
  html("span","Change in "+metric,headings);
  for(const p of preds)html("span",learner(p),headings);
  item.fields.forEach((f,i)=>{
    const line=node(sheet,"field-line");
    html("b",f,line);
    preds.forEach((p,j)=>{
      const r=rows.find(v=>v.predictor===p&&v.index===i);
      const cell=html("span",undefined,line,indices[j]===i?"strongest":"");
      cell.dataset.predictor=learner(p);
      const amount=html("span",delta(r.effect,4),cell,r.effect<0?"loss":"");
      amount.style.setProperty("--fill",100*Math.abs(r.effect)/bound+"%");
      if(indices[j]===i)amount.title="Largest positive change for "+learner(p);
    });
  });
  html("p","We keep the text-presence flags and remove one field’s answer probabilities at a time, then refit. Positive values mean the field helped. Bold marks each predictor’s largest positive gain. Each value is the median paired change over "+rows[0].models+" models.",card,"fine");
  html("p","Only separate questions are used here. Two fields can carry the same information, so a small drop alone does not establish that a field can be skipped.",card,"fine");
  const actions=node(card,"links");
  if(short&&D.complements?.length)button(actions,"Compare gains across datasets →",()=>goTo("gains",{mode:"map"}),"link");
  button(actions,"Inspect one model →",()=>goTo("gains",{mode:"context",data:d,predictor:preds[0]}),"link");
  exportRows(header,rows,"text-fields");
  exportRows(actions,fieldEffects,"all-text-fields");
  actions.lastElementChild.textContent="All fields · CSV ↓";
  actions.lastElementChild.setAttribute("aria-label","Download all field comparisons as CSV");
}
