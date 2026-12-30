// Benchmark findings use the full roster. Choosing two models is a separate view.
function rosterRange(values){
  const known=values.filter(finite);
  if(!known.length)return "—";
  const lo=Math.min(...known),hi=Math.max(...known);
  return lo===hi?integer(lo):integer(lo)+"–"+integer(hi);
}
function answerDistribution(card){
  const axesByGroup=Object.entries(groups).map(([id,g])=>[id,g.keys.filter(k=>scoreKeys.includes(k))])
    .filter(([,keys])=>keys.length);
  if(!axesByGroup.length)return;
  const phase=loadLabel("insight",axesByGroup.map(([id])=>id));
  const keys=axesByGroup.find(([id])=>id===phase)[1];
  const head=heading(card,"Group A   /   Answer diagnostics","What can we learn from the answers?",{
    A1:"Do answer probabilities distinguish outcomes? Does the model’s confidence match how often it is right?",
    A2:"Answers should follow a change in meaning and barely move when only the presentation changes.",
    A3:"We check whether texts that a general encoder places close together also receive similar answers."
  }[phase]);
  const rows=keys.flatMap(k=>measureRows(k,"",false).filter(r=>finite(r.value)).map(r=>
    ({component:r.id,measure:k,value:r.value,tasks:r.n,expected_datasets:r.total})));
  exportRows(head,rows,"answer-distributions");
  segment(card,"Behaviour summary",axesByGroup.map(([id])=>[id,id+" · "+({A1:"Quality",A2:"Robustness",A3:"Similar texts"})[id]]),
    phase,insight=>setState({insight}));
  const measured=keys.filter(k=>rows.some(r=>r.measure===k));
  if(!measured.length){
    html("p","No model has complete measurements for this group yet.",card,"note");
    button(card,"Explore "+groups[phase].name.toLowerCase()+" →",()=>goTo("behaviour",{phase}),"link");
    return;
  }
  const preferred={A1:"calibration",A2:"validity"}[phase];
  const lead=measured.includes(preferred)?preferred:measured[0];
  const leading=rows.filter(r=>r.measure===lead),middle=median(leading.map(r=>r.value));
  const read=node(card,"lead-stat");
  html("b",lead==="calibration"?fmt(100*middle,1)+" pp":showVal(middle,lead),read);
  html("span",({
    calibration:"median calibration error on classification tasks",
    validity:"of informative meaning reversals followed",
    a3_similarity:"correlation between text distances and answer distances"
  }[lead]||titleOf(lead).toLowerCase())+(lead==="calibration"?" across ":", the median across ")+count(leading.length,"model")+" with complete coverage.",read);
  const picked=loadLabel("focus",models,"");
  const header=node(card,"metric-row metric-hdr");
  for(const s of ["Measure","Range across models",picked?"Selected":"Median"])html("span",s,header);
  for(const key of measured){
    const points=rows.filter(r=>r.measure===key),values=points.map(r=>r.value);
    const lo=Math.min(...values),hi=Math.max(...values),m=median(values);
    const chosen=points.find(r=>r.component===picked)?.value;
    const b=button(card,undefined,()=>goTo("behaviour",{phase,measure:key,detail:"measure",focus:picked}),"metric-row");
    b.title=helpOf(key);
    b.setAttribute("aria-label",titleOf(key)+(phase==="A3"?"":lower(key)?", lower is better":", higher is better")+
      ". "+count(points.length,"model")+", from "+showVal(lo,key)+" to "+showVal(hi,key)+", median "+showVal(m,key)+
      (picked?". "+label(picked)+": "+(finite(chosen)?showVal(chosen,key):"no complete measurement"):"")+". Open details.");
    html("span",titleOf(key)+(phase==="A3"?"":lower(key)?" ↓":" ↑"),b);
    const range=html("span",undefined,b,"metric-range");
    html("span",showVal(lo,key),range);
    const track=html("span",undefined,range,"dot-track");
    // Reserve a dot radius at either endpoint, including the selected outline.
    const position=v=>lo===hi?"50%":"calc(7px + (100% - 14px) * "+((v-lo)/(hi-lo))+")";
    for(const {value,component} of points){
      const dot=html("i",undefined,track,component===picked?"marked":"");
      dot.style.left=position(value);
      dot.title=label(component)+" · "+showVal(value,key);
    }
    const mid=html("em",undefined,track);
    mid.style.left=position(m);mid.title="Median · "+showVal(m,key);
    html("span",showVal(hi,key),range);
    html("strong",showVal(picked?chosen:m,key),b);
  }
  const detail={
    A1:"Calibration error averages the absolute gaps between confidence and accuracy within confidence bands. A model can separate classes well and still be overconfident.",
    A2:"Ignoring the question can also produce stable answers. We measure presentation effects beyond repeat-run variation.",
    A3:"Neither high nor low alignment is better. Different distance rankings alone cannot tell us whether the predictor improves."
  };
  html("small",detail[phase],card);
  const coverage=rosterRange(measured.map(k=>rows.filter(r=>r.measure===k).length));
  html("p","Each dot is one model with complete coverage ("+coverage+" of "+integer(models.length)+
    " per measure). The line marks the median. Scales differ between rows. Select a row for details.",card,"chart-tip");
  const bottom=node(card,"compare-picker");
  choose(bottom,"find-model","Highlight",[["","All models"],...entries(models,label)],picked,focus=>setState({focus}));
  button(bottom,"Explore "+groups[phase].name.toLowerCase()+" →",()=>goTo("behaviour",{phase,focus:picked}),"link");
}

// A change is one paired score difference for a dataset and a fixed tabular predictor.
// Give each dataset equal weight even if a future release has unequal predictor coverage.
function gainBreakdown(rows){
  rows=rows.filter(r=>finite(r.change));
  const higher=rows.filter(r=>r.change>.001).length,lower=rows.filter(r=>r.change<-.001).length;
  function average(regression){
    const group=rows.filter(r=>(r.metric==="r2")===regression);
    return mean(distinct(group.map(r=>r.dataset)).map(id=>mean(group.filter(r=>r.dataset===id).map(r=>r.change))));
  }
  return {higher,lower,tied:rows.length-higher-lower,auc:average(false),r2:average(true),n:rows.length};
}
// Every cell has already passed the complete, version-matched panel check in Python.
// The sensitivity view changes only the reduction over decision models.
function selectedComplements(cells,stat){
  const useMean=stat==="mean"&&cells.every(r=>finite(r.mean_score)&&finite(r.mean_change));
  // Download the same unit and statistic the chart displays, with the matched arms.
  return cells.map(({median_score,mean_score,change,mean_change,...id})=>({...id,
    aggregate:useMean?"mean":"median",augmented:useMean?mean_score:median_score,change:useMean?mean_change:change}));
}
function modelReducer(box,cells,stat){
  if(!cells.length||!cells.every(r=>finite(r.mean_score)&&finite(r.mean_change)))return;
  segment(box,"Across decision models",[["median","Median model gain"],["mean","Mean model gain"]],stat,
    aggregate=>setState({aggregate}));
}
function familySummary(rows){
  const n=distinct(rows.map(r=>r.dataset));
  const avg=field=>mean(n.map(id=>mean(rows.filter(r=>r.dataset===id).map(r=>r[field]))));
  return {datasets:n.length,baseline:avg("baseline"),augmented:avg("augmented"),change:avg("change")};
}
// Compare exactly the same dataset, task, predictor and model panel in every arm.
function matchedTextArms(rows,phases){
  const pairs=new Map();
  for(const row of rows){
    if(!phases.includes(row.evaluation))continue;
    const key=JSON.stringify([row.dataset,row.metric,row.predictor,row.models,row.aggregate]);
    if(!pairs.has(key))pairs.set(key,{});
    const pair=pairs.get(key);
    if(pair[row.evaluation]||!finite(row.change))return [];
    pair[row.evaluation]=row;
  }
  const arms=[...pairs.values()];
  return arms.every(p=>phases.every(k=>p[k]))?arms:[];
}
function replaceOrAdd(rows){
  const arms=matchedTextArms(rows,["B1","B3"]);
  if(arms.some(p=>!finite(p.B1.augmented)||!finite(p.B3.baseline)))return [];
  return distinct(arms.map(p=>p.B3.dataset)).map(dataset=>{
    const matched=arms.filter(p=>p.B3.dataset===dataset);
    const {metric,aggregate,models}=matched[0].B3;
    const replace=mean(matched.map(p=>p.B1.augmented-p.B3.baseline));
    const add=mean(matched.map(p=>p.B3.change));
    return {dataset,metric,aggregate,models,predictors:matched.map(p=>p.B3.predictor).join(" "),
      replace,add};
  });
}
function replaceDetail(card,rows){
  const matched=replaceOrAdd(rows);
  if(!matched.length)return;
  const hits=edge=>matched.filter(r=>r.replace < -edge&&r.add>edge).length;
  const block=more(card,"Decision features helped alongside tuned E5 but scored lower in its place on "+
    hits(0)+" of "+count(matched.length,"dataset")+".");
  html("p","Both changes start from the same predictor with structured inputs and fine-tuned E5. "+
    "Replace switches from E5 to decision features. Add keeps E5 and includes the same decision features. "+
    "We average the selected predictors within each dataset. The drop and the gain both exceeded 0.001 on "+count(hits(.001),"dataset")+".",block);
  exportRows(block,matched,"replace-or-add");
  table(block,["Dataset","Metric","Replace","Add"],matched,r=>[dataName(r.dataset),
    r.metric==="r2"?"R²":"AUC",delta(r.replace,5),delta(r.add,5)],"replace-add");
}
function gainHeadline(rows){
  const families=[false,true].map(reg=>rows.filter(r=>(r.metric==="r2")===reg)).filter(a=>a.length);
  const diminishing=families.length&&families.every(group=>{
    const stages=["B1","B2","B3"],arms=matchedTextArms(group,stages);
    if(!arms.length)return false;
    const [structured,frozen,tuned]=stages.map(k=>familySummary(arms.map(p=>p[k])));
    return structured.change>frozen.change&&frozen.change>tuned.change&&tuned.change>0;
  });
  return diminishing?"Average gains shrink but remain positive after fine-tuning":
    "What changes when we add decision features?";
}
function tailMessage(box,values,roster){
  const low=values.filter(r=>roster.includes(r.component)&&meta.get(r.dataset)?.task==="regression"&&
      finite(r.score)&&r.score<0&&finite(r.raw_gain)).sort((a,b)=>a.score-b.score)[0];
  if(!low)return;
  html("p","A negative R² can strongly affect a mean. "+label(low.component)+" with "+learner(low.predictor)+
    " scored "+fmt(low.score,2)+" on "+dataName(low.dataset)+" in B1. This result is retained.",box,"tail-note");
}
function complementSummary(card){
  const cells=D.complements||[];
  if(!cells.length)return;
  const data=selectedComplements(cells,state.aggregate),stat=data[0].aggregate;
  const labels={B1:"Structured",B2:"+ Frozen E5",B3:"+ Tuned E5"};
  const opts=distinct(data.map(r=>r.predictor));
  const predictor=loadLabel("over",opts,"all");
  const scope=loadLabel("subset",["all","classification","regression"]);
  const rows=data.filter(r=>(scope==="all"||(scope==="regression")===(r.metric==="r2"))&&
    (predictor==="all"||predictor===r.predictor));
  const head=heading(card,"Prediction gains  /  B1–B3",gainHeadline(rows),
    "Start with structured inputs and text availability. B2 also includes frozen E5 embeddings. B3 uses fine-tuned E5 instead. The change in each row comes from adding the same decision probabilities.");
  const filter=node(card,"headline-options");
  choose(filter,"find-predictor","Predictor",[["all","All predictors"],...entries(opts,learner)],predictor,over=>setState({over}));
  modelReducer(filter,cells,stat);
  segment(filter,"Task family",[["all","All tasks"],["classification","Classification"],["regression","Regression"]],scope,
    subset=>setState({subset}));
  if(!rows.length){html("p","No comparisons for this selection.",card,"note");return;}
  exportRows(head,rows,"complements");
  const pair=node(card,"outcome-pair");
  for(const [subset,unit] of [["classification","AUC"],["regression","R²"]]){
    const panel=rows.filter(r=>(subset==="regression")===(r.metric==="r2"));
    if(!panel.length)continue;
    const pane=node(pair,"outcome-panel"),header=node(pane,"outcome-title");
    html("h3",subset==="regression"?"Regression":"Classification",header);
    html("span",count(distinct(panel.map(r=>r.dataset)).length,"dataset")+" · "+unit,header);
    const phases=distinct(panel.map(r=>r.evaluation));
    const metrics=phases.map(k=>[k,familySummary(panel.filter(r=>r.evaluation===k))]);
    const shifts=metrics.map(([,stats])=>stats.change).filter(finite);
    const min=Math.min(0,...shifts),max=Math.max(0,...shifts);
    const scale=v=>100*(v-min)/(max-min||1)+"%";
    const columns=node(pane,"effect-grid effect-labels");
    for(const text of ["Starting inputs","Before → After","Δ "+unit])html("span",text,columns);
    for(const [k,v] of metrics){
      const line=button(pane,undefined,()=>goTo("gains",{mode:"map",outcome:k,subset,predictor,aggregate:stat}),"effect-grid effect-row");
      const factor=html("span",undefined,line,"effect-input");
      html("span",k,factor,"index");html("b",labels[k],factor);
      html("span",fmt(v.baseline,3)+" → "+fmt(v.augmented,3),line,"effect-before");
      const result=html("strong",delta(v.change,4),line,v.change<0?"loss":"gain");
      html("span","↗",result).setAttribute("aria-hidden","true");
      const path=html("span",undefined,line,"effect-track");
      const bar=html("i",undefined,path,v.change<0?"diminish":"");
      bar.style.left=scale(Math.min(0,v.change));
      bar.style.width=100*Math.abs(v.change)/(max-min||1)+"%";
      if(min<0)html("i",undefined,path,"origin").style.left=scale(0);
      line.title="Inspect "+k+" on "+count(v.datasets,"dataset")+" · "+unit+" "+fmt(v.baseline,5)+" → "+fmt(v.augmented,5);
    }
    const selected=loadLabel("outcome",phases,phases.at(-1)),selectedRows=panel.filter(r=>r.evaluation===selected);
    const g=gainBreakdown(selectedRows),foot=node(pane,"outcome-foot");
    html("b",selected+" pairs",foot);
    for(const [key,text] of [["higher","higher"],["tied","similar"],["lower","lower"]])
      html("span",g[key]+" "+text,foot,key);
  }
  const key=node(card,"stat-detail");
  const all=distinct(rows.map(r=>r.evaluation));
  const outcome=loadLabel("outcome",all,all.at(-1));
  if(all.length>1){
    choose(key,"compare-counts","Count pairs for",all.map(k=>[k,k+" · "+labels[k]]),outcome,outcome=>setState({outcome}));
  }
  html("small","A pair is one dataset and predictor. Similar means within ±0.001. Bar lengths compare changes within each task family. Select a row to see the individual pairs.",key);
  replaceDetail(card,rows);
  const about=more(card,"How to read these gains");
  html("p","We average five folds before comparing inputs. Within each dataset and predictor, take the "+stat+" change over "+
    rosterRange(rows.map(r=>r.models))+" fixed decision models. Then average predictors within each dataset and give every dataset equal weight. "+
    "The median can correspond to different models in different pairs. The mean is more sensitive to extreme scores. The displayed change uses unrounded values.",about);
  html("p","B2 adds a frozen E5-small embedding to B1. B3 uses E5-small fine-tuned on the training labels instead. Each uses 32 components per text field. The second score in each row includes decision probabilities from joint and per-field requests. A gain can mean that the predictor found existing information easier to use.",about);
  html("p","Classification uses ROC AUC, averaged equally over one-vs-rest classes for multiclass tasks. Regression uses R². Higher is better for both. The pair counts describe direction and size, without testing significance.",about);
  if(scope!=="classification"&&all.includes("B1"))tailMessage(stat==="mean"?card:about,
    D.paired_gains.filter(r=>rows.some(c=>c.evaluation==="B1"&&c.dataset===r.dataset&&c.predictor===r.predictor)),fixedModels);
}
function modelChoice(){
  const n=scoreByModel.get(ranked[0])?.datasets;
  const paths=matchedRanks(D.paired_gains,ranked,preds,n);
  const timed=gpuTime?costScores("utility"):[],best=efficientSet(timed);
  if(!paths.length&&!best.length)return;
  const pair=node(root,"choice-grid");
  if(paths.length){
    const card=node(pair,"card choice");
    heading(card,"B1   /   Matched tasks","Does the same model lead for every predictor?");
    html("p","Models are ranked by the share of the remaining gap to a perfect score they close on the same "+count(n,"dataset")+".",card);
    for(const [i,p] of preds.entries()){
      const top=paths.filter(r=>r.places[i]===1);
      if(!top.length)continue;
      const max=top[0].values[i];
      const line=button(card,undefined,()=>goTo("gains",{mode:"matrix",units:"paths",focus:top[0].id}),"choice-line");
      html("span",learner(p),line);
      html("b",top.length===1?label(top[0].id):count(top.length,"model")+" tied",line);
      html("strong",pct(max),line);
    }
    button(card,"See every model’s rank →",()=>goTo("gains",{mode:"matrix",units:"paths"}),"link");
  }
  if(best.length){
    const card=node(pair,"card choice");
    heading(card,"B1   /   Extraction cost","What does a larger compute budget buy?");
    html("p","Choose a time budget to find the largest share of the gap closed among "+count(timed.length,"model")+". "+frontierDevices("utility")[0]+" time includes loading, batch overhead and recorded interruptions. Choices use point estimates.",card);
    const group=node(card,"cost-choice");
    const selected=best.find(p=>p.id===state.spending)||best.at(-1);
    choose(group,"find-cost","Allocated GPU seconds per 1,000 requests",best.map(r=>[r.id,fmt(Math.ceil(r.x*10)/10,1)+" s"]),selected.id,spending=>setState({spending}));
    const read=node(group,"choice-read");
    html("span",label(selected.id),read);html("strong",pct(selected.y),read);
    html("small","Gap closed",read);
    button(card,"Explore the efficiency frontier →",()=>goTo("frontier",{focus:selected.id}),"link");
  }
}
function findings(){
  const lead=banner("Open evaluation framework   /   First benchmark",
    "When does asking about the target make text more useful?",
    "A decision model reads a row’s text and a question about the target. It sees no training labels. Its answer probabilities become extra inputs for the tabular predictor.");
  scopeLinks(lead);
  if(!models.length){html("p","This release contains no measured decision models.",root,"note");return;}
  if(D.complements?.length)complementSummary(node(root,"card headline-card"));
  // Pick a question, then render only that evidence. Recomputing field and label
  // summaries on every filter change used to tie their cost to unrelated views.
  const lenses=[];
  if(D.within_task_links?.length)lenses.push(["link","Signals of gain",rankAgreementPanel]);
  if(D.behaviour.some(r=>finite(r.value)))lenses.push(["answers","Answer patterns",()=>answerDistribution(node(root,"card evidence-a"))]);
  if(D.leaderboard?.length&&D.cost?.length)lenses.push(["choice","Model & cost",modelChoice]);
  if(D.label_budget?.length)lenses.push(["labels","Few labels",()=>budgetPanel(node(root,"card budget-summary"),true)]);
  if(fieldEffects.length)lenses.push(["fields","Text fields",()=>fieldPanel(node(root,"card field-summary"),true)]);
  if(lenses.length){
    const lens=loadLabel("section",lenses.map(([id])=>id),state.insight&&lenses.some(x=>x[0]==="answers")?"answers":lenses[0][0]);
    const guide=node(root,"evidence-path");
    html("h2","When are the extra calls worthwhile?",guide);
    segment(guide,"Explore the evidence",lenses.map(([id,name])=>[id,name]),lens,section=>setState({section}));
    lenses.find(([id])=>id===lens)[2]();
  }
  const foot=node(root,"context-foot");
  html("p","MulTaBench selected tasks where text helps and learning from labels improves the text representation. These results tell us how to use that signal. They cannot tell us how often arbitrary tables contain useful text.",foot);
  button(foot,"Explore the datasets →",()=>goTo("datasets"),"link");
}
