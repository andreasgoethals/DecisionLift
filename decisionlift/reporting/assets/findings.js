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
  const head=heading(card,"Group A   /   Model behaviour","What can we learn from the answers?",{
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
    for(const {value,component} of points){
      const dot=html("i",undefined,track,component===picked?"marked":"");
      dot.style.left=lo===hi?"50%":100*(value-lo)/(hi-lo)+"%";
      dot.title=label(component)+" · "+showVal(value,key);
    }
    const mid=html("em",undefined,track);
    mid.style.left=lo===hi?"50%":100*(m-lo)/(hi-lo)+"%";mid.title="Median · "+showVal(m,key);
    html("span",showVal(hi,key),range);
    html("strong",showVal(picked?chosen:m,key),b);
  }
  const detail={
    A1:"Calibration error averages the absolute gaps between confidence and accuracy within confidence bands. A model can separate classes well and still be overconfident.",
    A2:"Ignoring the question can also produce stable answers. We measure presentation effects beyond repeat-run variation.",
    A3:"Neither high nor low alignment is better. A difference may signal complementary information, which Group B tests."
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
function complementSummary(card){
  const data=D.complements||[];
  if(!data.length)return;
  const labels={B1:"Structured",B2:"+ Generic E5",B3:"+ Fine-tuned E5"};
  const head=heading(card,"Group B   /   Prediction gains","What do answer probabilities add?",
    "We keep the predictor and test rows fixed. Each row shows how much the score changes when we add decision features to that baseline.");
  const scope=loadLabel("subset",["all","classification","regression"]);
  const predictor=loadLabel("over",distinct(data.map(r=>r.predictor)),"all");
  const rows=data.filter(r=>finite(r.change)&&(scope==="all"||(scope==="regression")===(r.metric==="r2"))&&(predictor==="all"||predictor===r.predictor));
  exportRows(head,rows,"complements");
  const fields=node(card,"b-options");
  segment(fields,"Task family",[["all","All tasks"],["classification","Classification"],["regression","Regression"]],scope,
    subset=>setState({subset}));
  const pickPredictor=box=>choose(box,"find-predictor","Predictor",
    [["all","All predictors"],...entries(distinct(data.map(r=>r.predictor)),learner)],predictor,over=>setState({over}));
  if(!rows.length){
    html("p","No comparisons for these tasks.",card,"note");
    pickPredictor(node(card,"compare-picker"));
    return;
  }
  const options=distinct(rows.map(r=>r.evaluation));
  const selected=loadLabel("outcome",options,options.includes("B3")?"B3":options.at(-1));
  const describe={B1:"structured inputs",B2:"generic E5 embeddings",B3:"fine-tuned E5 embeddings"};
  const gains=Object.fromEntries(options.map(k=>[k,gainBreakdown(rows.filter(r=>r.evaluation===k))]));
  const g=gains[selected],read=node(card,"lead-stat");
  html("b",g.higher+" / "+g.n,read);
  html("span","dataset–predictor pairs gained more than 0.001 after adding answers to "+describe[selected]+"."+
    (predictor==="all"?" Predictors share the same datasets.":""),read);
  const columns=scope==="all"?[["auc","Δ AUC"],["r2","Δ R²"]]:scope==="classification"?[["auc","Δ AUC"]]:[["r2","Δ R²"]];
  const tbl=node(card,"gains-summary");tbl.style.setProperty("--units",columns.length);
  const hdr=node(tbl,"change-line metric-hdr");
  for(const s of ["Baseline","Comparisons",...columns.map(([,title])=>title)])html("span",s,hdr);
  for(const k of options){
    const a=gains[k],row=button(tbl,undefined,()=>setState({outcome:k}),"change-line");
    row.setAttribute("aria-pressed",k===selected);row.dataset.control="over-"+k;
    const name=html("span",undefined,row);html("b",k,name);html("span",labels[k],name);
    const line=html("span",undefined,row,"outcomes");
    for(const key of ["higher","tied","lower"])html("i",undefined,line,key).style.width=100*a[key]/a.n+"%";
    row.title=k+" · "+a.higher+" higher, "+a.tied+" within ±0.001, "+a.lower+" lower";
    row.setAttribute("aria-label",row.title+" · "+labels[k]+columns.map(([key,unit])=>" · "+unit+" "+delta(a[key],4)).join(""));
    for(const [key] of columns)html("strong",delta(a[key],4),row);
  }
  const legend=node(card,"result-key");
  for(const [key,words] of [["higher","higher"],["tied","within ±0.001"],["lower","lower"]])
    html("span",g[key]+" "+words,legend,key);
  html("small",(options.includes("B3")?"B3 is the stricter test because its text encoder has already learned from the training labels. ":"")+
    "Gains vary by table and predictor, and an average can hide losses.",card);
  const shown=rows.filter(r=>r.evaluation===selected);
  const tasks=regression=>distinct(shown.filter(r=>(r.metric==="r2")===regression).map(r=>r.dataset)).length;
  const bases=columns.map(([key,unit])=>unit+" covers "+count(tasks(key==="r2"),key==="r2"?"regression dataset":"classification dataset"));
  html("p","For "+selected+", "+bases.join(" and ")+". Each change is the median across "+rosterRange(shown.map(r=>r.models))+
    " models, averaged over predictors and then datasets. All baselines include text availability. Select a row to see its counts.",card,"chart-tip");
  const bottom=node(card,"compare-picker");
  pickPredictor(bottom);
  button(bottom,"Inspect "+selected+" by dataset →",()=>goTo("gains",{mode:"map",subset:scope,predictor,outcome:selected}),"link");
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
    html("p","Choose a time budget to find the largest share of the gap closed among "+count(timed.length,"model")+". "+hardware[0]+" time covers feature extraction only.",card);
    const group=node(card,"cost-choice");
    const selected=best.find(p=>p.id===state.spending)||best.at(-1);
    choose(group,"find-cost","GPU seconds per 1,000 requests",best.map(r=>[r.id,fmt(Math.ceil(r.x*10)/10,1)+" s"]),selected.id,spending=>setState({spending}));
    const read=node(group,"choice-read");
    html("span",label(selected.id),read);html("strong",pct(selected.y),read);
    html("small","Gap closed",read);
    button(card,"Explore the efficiency frontier →",()=>goTo("frontier",{focus:selected.id}),"link");
  }
}
function findings(){
  const lead=banner("DecisionLift    /    Findings","How decision models read text and when their answers help",
    "A decision model reads a row’s text and a question about the target. It gives each answer a probability without seeing labelled examples. We test those answers, then give them to a tabular predictor as extra features.");
  scopeLinks(lead);
  if(!models.length){html("p","This release contains no measured decision models.",root,"note");return;}
  const two=node(root,"study-results");
  if(D.behaviour.length)answerDistribution(node(two,"card evidence-a"));
  if(D.complements?.length)complementSummary(node(two,"card beyond"));
  // Only render the selected analysis. Expensive budget curves and field
  // refits used to be summarised anew on every unrelated filter change.
  const lenses=[];
  if(D.within_task_links?.length)lenses.push(["link","Behaviour and gain",rankAgreementPanel]);
  if(D.leaderboard?.length&&D.cost?.length)lenses.push(["choice","Predictors and cost",modelChoice]);
  if(D.label_budget?.length)lenses.push(["labels","Training labels",()=>budgetPanel(node(root,"card budget-summary"),true)]);
  if(fieldEffects.length)lenses.push(["fields","Text fields",()=>fieldPanel(node(root,"card field-summary"),true)]);
  if(lenses.length){
    const lens=loadLabel("section",lenses.map(([id])=>id));
    const guide=node(root,"evidence-path");
    html("h2","When are the extra calls worthwhile?",guide);
    segment(guide,"Explore the evidence",lenses.map(([id,name])=>[id,name]),lens,section=>setState({section}));
    lenses.find(([id])=>id===lens)[2]();
  }
  const foot=node(root,"context-foot");
  html("p","MulTaBench selected datasets where text helps and learning from labels improves the text representation. This benchmark tests how to use that signal. It cannot tell us how often arbitrary tables contain useful text.",foot);
  button(foot,"Explore the datasets →",()=>goTo("datasets"),"link");
}
