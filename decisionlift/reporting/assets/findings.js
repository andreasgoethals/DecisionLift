// Benchmark findings use the full roster. Choosing two models is a separate view.
function rosterRange(values){
  const known=values.filter(finite);
  if(!known.length)return "—";
  const lo=Math.min(...known),hi=Math.max(...known);
  return lo===hi?integer(lo):integer(lo)+"–"+integer(hi);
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
function replaceOrAdd(rows,phase="B3"){
  const arms=matchedTextArms(rows,["B1",phase]);
  if(arms.some(p=>!finite(p.B1.augmented)||!finite(p[phase].baseline)))return [];
  return distinct(arms.map(p=>p[phase].dataset)).map(dataset=>{
    const matched=arms.filter(p=>p[phase].dataset===dataset);
    const {metric,aggregate,models}=matched[0][phase];
    const replace=mean(matched.map(p=>p.B1.augmented-p[phase].baseline));
    const add=mean(matched.map(p=>p[phase].change));
    return {dataset,metric,aggregate,models,predictors:matched.map(p=>p[phase].predictor).join(" "),
      replace,add};
  });
}
function tailMessage(box,values,roster){
  const low=values.filter(r=>roster.includes(r.component)&&meta.get(r.dataset)?.task==="regression"&&
      finite(r.score)&&r.score<0&&finite(r.raw_gain)).sort((a,b)=>a.score-b.score)[0];
  if(!low)return;
  html("p","A negative R² can strongly affect a mean. "+label(low.component)+" with "+learner(low.predictor)+
    " scored "+fmt(low.score,2)+" on "+dataName(low.dataset)+" when added to structured inputs. This result is retained.",box,"tail-note");
}
const embeddingStages={B2:"Frozen E5-small",B3:"Fine-tuned E5-small"};
// Shorten at a word boundary. The tooltip and the table keep the full name.
const shortName=id=>{const t=meta.get(id)?.short||dataName(id);return t.length<=26?t:t.slice(0,25).replace(/\s+\S*$/,"")+"…";};
// One dot per dataset. Both axes subtract the same embedding score, so the domain
// covers every embedding and predictor choice and a dot moves only when its value does.
function replaceAddPlot(box,rows,domain,unit,tone,open){
  const area=node(box,"scatter replace-add-plot"),width=Math.max(236,Math.floor(area.getBoundingClientRect().width));
  const small=width<430,left=small?47:55,right=width-12,top=30,bottom=small?236:284,H=bottom+46;
  const svg=el("svg",{width:"100%",viewBox:[0,0,width,H].join(" "),role:"group",
    "aria-label":"Change in "+unit+" when the answers replace or join the embedding, for "+count(rows.length,"dataset")},area);
  const x=scale(...domain.replace,left,right),y=scale(...domain.add,bottom,top);
  for(const t of ticks(...domain.add,4)){
    el("line",{x1:left,x2:right,y1:y(t),y2:y(t),class:t===0?"axis":"grid"},svg);
    el("text",{x:left-8,y:y(t)+4,"text-anchor":"end"},svg,delta(t,2));
  }
  for(const t of ticks(...domain.replace,small?4:6)){
    if(t===0)el("line",{x1:x(t),x2:x(t),y1:top,y2:bottom,class:"axis"},svg);
    el("text",{x:x(t),y:bottom+17,"text-anchor":"middle"},svg,delta(t,2));
  }
  el("text",{x:0,y:14,class:"axis-label"},svg,"Join the embedding · Δ "+unit+" ↑");
  el("text",{x:right,y:H-6,class:"axis-label","text-anchor":"end"},svg,"Replace the embedding · Δ "+unit+" →");
  const tip=node(area,"tooltip");tip.hidden=true;
  const describe=r=>dataName(r.dataset)+" · replace "+delta(r.replace,4)+" · join "+delta(r.add,4);
  // Name the points that carry the comparison. Every other name is in the tooltip and the table.
  const by=k=>[...rows].sort((a,b)=>a[k]-b[k]);
  const named=new Set([by("replace")[0],by("replace").at(-1),by("add").at(-1)].filter(Boolean).map(r=>r.dataset));
  const boxes=rows.map(r=>[x(r.replace)-6,y(r.add)-6,12,12]);
  const free=b=>b[0]>=left&&b[0]+b[2]<=right&&b[1]>=top-8&&b[1]+b[3]<=bottom&&
    !boxes.some(o=>b[0]<o[0]+o[2]&&o[0]<b[0]+b[2]&&b[1]<o[1]+o[3]&&o[1]<b[1]+b[3]);
  const crosses=b=>Number(b[0]<x(0)&&x(0)<b[0]+b[2])+Number(b[1]<y(0)&&y(0)<b[1]+b[3]);
  for(const r of [...rows].sort((a,b)=>Number(named.has(a.dataset))-Number(named.has(b.dataset)))){
    const cx=x(r.replace),cy=y(r.add);
    const g=el("g",{class:"dot","data-control":"replace-"+unit+"-"+r.dataset,tabindex:"0",role:"button","aria-label":describe(r)+". Open this dataset."},svg);
    el("circle",{cx,cy,r:6,class:"pair-mark",style:"fill:"+tone},g);
    el("circle",{cx,cy,r:12,fill:"transparent"},g);
    if(named.has(r.dataset)){
      const text=shortName(r.dataset),wide=6.4*text.length;
      const spot=[[cx+10,cy-7],[cx-10-wide,cy-7],[cx-wide/2,cy-23],[cx-6,cy-23],[cx+6-wide,cy-23]].map(p=>[...p,wide,14]).filter(free).sort((a,b)=>crosses(a)-crosses(b))[0];
      if(spot){
        el("text",{x:spot[0]+wide/2,y:spot[1]+11,"text-anchor":"middle",class:"dot-name"},g,text);boxes.push(spot);
      }
    }
    const show=visible=>{
      tip.hidden=!visible;
      if(!visible)return;
      tip.textContent=describe(r);
      tip.style.left=Math.max(0,Math.min(width-tip.offsetWidth,cx-tip.offsetWidth/2))+"px";
      tip.style.top=(cy>62?cy-tip.offsetHeight-13:cy+14)+"px";
    };
    g.onfocus=g.onmouseenter=()=>show(true);g.onblur=g.onmouseleave=()=>show(false);
    g.onclick=()=>open(r.dataset);
    g.onkeydown=e=>{if(["Enter"," "].includes(e.key)){e.preventDefault();open(r.dataset);}};
  }
  return svg;
}
function fixedSignCounts(checks){
  const rows=[];
  for(const unit of distinct(checks.map(r=>r.unit))){
    for(const margin of distinct(checks.filter(r=>r.unit===unit).map(r=>r.margin)).sort((a,b)=>a-b)){
      const part=checks.filter(r=>r.unit===unit&&r.margin===margin);
      const total=key=>part.reduce((n,r)=>n+r[key],0);
      rows.push({unit,margin,opposite:total("worse_alone_but_helps"),n:total("comparisons")});
    }
  }
  return rows;
}
function sameModelCheck(card,stage,predictor){
  const checks=(D.fixed_model_checks||[]).filter(r=>r.evaluation===stage&&(predictor==="all"||r.predictor===predictor));
  if(!checks.length)return;
  const block=more(card,"What if we keep the same decision model?");
  html("p","For each model, dataset and predictor, count how often replacing "+embeddingStages[stage]+
    " hurts and adding the very same answers helps. Both changes must exceed the margin shown. Each comparison uses individual scores, so the mean or median setting has no effect.",block);
  const rows=fixedSignCounts(checks);
  table(block,["Metric","Margin","Both changes"],rows,
    r=>[r.unit,String(r.margin),integer(r.opposite)+" / "+integer(r.n)],"same-model");
  html("p","The margins show how much depends on small changes. The counts reuse the same datasets and folds.",block,"fine");
  exportRows(block,checks,"same-model-checks");
}
function complementSummary(card){
  const cells=selectedComplements(D.complements||[],state.aggregate);
  if(!cells.length)return;
  const all=Object.fromEntries(Object.keys(embeddingStages).map(k=>[k,replaceOrAdd(cells.filter(r=>r.evaluation==="B1"||r.evaluation===k),k)]));
  const stages=Object.keys(all).filter(k=>all[k].length);
  // A release without embedding baselines can still show what the answers add.
  if(!stages.length){gainMap(card);return;}
  const stage=loadLabel("outcome",stages,stages.includes("B3")?"B3":stages[0]),opts=distinct(cells.map(r=>r.predictor));
  const predictor=loadLabel("over",opts,"all"),stat=cells[0].aggregate;
  const pick=(k,p)=>p==="all"?all[k]:replaceOrAdd(cells.filter(r=>r.predictor===p&&(r.evaluation==="B1"||r.evaluation===k)),k);
  const rows=pick(stage,predictor),name=embeddingStages[stage].replace(/^F/,"f");
  const up=key=>rows.filter(r=>r[key]>0).length;
  const head=heading(card,"","Should the answers replace a text embedding or join it?",
    "Each dot is one dataset. Both comparisons start with the same predictor using structured columns and text embeddings. Above zero, answers help alongside the embedding. Left of zero, replacing it hurts.");
  exportRows(head,rows.map(r=>({embedding:embeddingStages[stage],...r})),"replace-or-join");
  const filter=node(card,"headline-options");
  segment(filter,"Embedding",stages.map(k=>[k,embeddingStages[k]]),stage,outcome=>setState({outcome}));
  choose(filter,"find-predictor","Predictor",[["all","Mean of "+count(opts.length,"predictor")],...entries(opts,learner)],predictor,over=>setState({over}));
  modelReducer(filter,D.complements,stat);
  const facts=node(card,"pair-facts");
  for(const [key,text] of [["replace","datasets score higher when the answers replace "+name],["add","datasets score higher when the answers join "+name]]){
    const fact=node(facts,"lead-stat");
    html("b",up(key)+" / "+rows.length,fact);html("span",text,fact);
  }
  const opposite=rows.filter(r=>r.add>0&&r.replace<0).length;
  const note=opposite?"On "+count(opposite,"dataset")+", adding the answers helps even though replacing the embedding hurts. ":"";
  html("p",note+"Counts use the sign of each difference. Some changes are very small.",card,"note");
  const scope=stages.flatMap(k=>pick(k,predictor));
  const pair=node(card,"outcome-pair"),tone=stage==="B2"?"var(--blue)":"var(--violet)";
  const panels=[];
  for(const reg of [false,true]){
    const part=rows.filter(r=>(r.metric==="r2")===reg);
    if(!part.length)continue;
    const pane=node(pair,"outcome-panel"),header=node(pane,"outcome-title"),unit=reg?"R²":"AUC";
    html("h3",reg?"Regression":"Classification",header);
    html("span","mean change  replace "+delta(mean(part.map(r=>r.replace)),3)+"  ·  join "+delta(mean(part.map(r=>r.add)),3),header);
    panels.push({pane,part,unit,reg});
  }
  for(const {pane,part,unit,reg} of panels){
    // Extreme fits of a single predictor would flatten the default view, so each view keeps its own scale.
    const same=scope.filter(r=>(r.metric==="r2")===reg);
    const domain={replace:extent([0,...same.map(r=>r.replace)],.09),add:extent([0,...same.map(r=>r.add)],.09)};
    replaceAddPlot(node(pane,"pair-plot"),part,domain,unit,tone,
      data=>goTo("gains",{mode:"context",data,predictor:predictor==="all"?opts[0]:predictor}));
  }
  const foot=node(card,"links");
  button(foot,"See the gain per dataset and predictor →",()=>goTo("gains",{mode:"map",outcome:stage}),"link");
  sameModelCheck(card,stage,predictor);
  const block=more(card,"Values and method");
  html("p","Each dot is one dataset. For each dataset and predictor we average five folds and take the "+stat+" over "+
    rosterRange(rows.map(r=>r.models))+" decision models. For the combined view we average the predictors equally. Both axes subtract the same embedding score, so shared baseline variation can induce correlation. "+
    "The two embeddings share one scale, so you can switch between them to see what fine-tuning changes.",block);
  html("p","Classification uses ROC AUC, averaged over one-vs-rest classes for multiclass tasks. Regression uses R². These are observed differences without a significance test. A gain can mean that the predictor found existing information easier to use.",block);
  table(block,["Dataset","Metric","Replace","Join"],rows,r=>[dataName(r.dataset),
    r.metric==="r2"?"R²":"AUC",delta(r.replace,4),delta(r.add,4)],"replace-add");
}
function modelChoice(){
  const n=scoreByModel.get(ranked[0])?.datasets;
  const paths=matchedRanks(D.paired_gains,ranked,preds,n);
  const timed=gpuTime?costScores("utility"):[],best=efficientSet(timed);
  if(!paths.length&&!best.length)return;
  const pair=node(root,"choice-grid");
  if(paths.length){
    const card=node(pair,"card choice");
    heading(card,"Matched tasks","Does the same model lead for every predictor?");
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
    heading(card,"Extraction cost","What does a larger compute budget buy?");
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
  const lead=banner("Open evaluation framework",
    "Can a question about the target make text more useful?",
    "A decision model reads a row’s text and a question about the target. It sees no training labels. Its answer probabilities become extra inputs for the tabular predictor.");
  scopeLinks(lead);
  if(!models.length){html("p","This release contains no measured decision models.",root,"note");return;}
  if(D.complements?.length)complementSummary(node(root,"card headline-card"));
  // Pick a question, then render only that evidence. Recomputing field and label
  // summaries on every filter change used to tie their cost to unrelated views.
  const lenses=[];
  if(D.label_budget?.length)lenses.push(["labels","How many labels?",()=>budgetPanel(node(root,"card budget-summary"),true)]);
  if(D.leaderboard?.length&&D.cost?.length)lenses.push(["choice","Which model?",modelChoice]);
  if(D.within_task_links?.length)lenses.push(["link","Which behaviour?",rankAgreementPanel]);
  if(fieldEffects.length)lenses.push(["fields","Which text field?",()=>fieldPanel(node(root,"card field-summary"),true)]);
  if(lenses.length){
    const lens=loadLabel("section",lenses.map(([id])=>id),lenses[0][0]);
    const guide=node(root,"evidence-path");
    html("h2","When are the answers worth their cost?",guide);
    segment(guide,"Explore the evidence",lenses.map(([id,name])=>[id,name]),lens,section=>setState({section}));
    lenses.find(([id])=>id===lens)[2]();
  }
  const foot=node(root,"context-foot");
  html("p","We use 18 of 20 MulTaBench core text datasets, screened for useful text and gains from adapting its representation. The results describe these selected tasks.",foot);
  button(foot,"Explore the datasets →",()=>goTo("datasets"),"link");
}
