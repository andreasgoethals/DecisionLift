// Benchmark findings use the full roster. Choosing two models is a separate view.
function answerDistribution(card){
  const axesByGroup=Object.entries(groups).map(([id,g])=>[id,g.keys.filter(k=>scoreKeys.includes(k))])
    .filter(([,keys])=>keys.length);
  if(!axesByGroup.length)return;
  const phase=loadLabel("insight",axesByGroup.map(([id])=>id));
  const keys=axesByGroup.find(([id])=>id===phase)[1];
  const head=heading(card,"Group A   /   Model behaviour",{
    A1:"How reliable are the answers?",A2:"Do models react to the right changes?",A3:"Do similar texts get similar answers?"
  }[phase]);
  const rows=keys.flatMap(k=>models.map(component=>({component,measure:k,value:val(component,k),
    tasks:k==="a3_similarity"?catalogue.length:axisRow(component,k)?.expected_datasets})).filter(r=>finite(r.value)));
  exportRows(head,rows,"answer-distributions");
  segment(card,"Behaviour summary",axesByGroup.map(([id])=>[id,id+" · "+({A1:"Quality",A2:"Robustness",A3:"Similarity"})[id]]),
    phase,insight=>setState({insight}));
  const read=node(card,"lead-stat");
  if(phase==="A1"&&keys.includes("calibration")){
    const rates=rows.filter(r=>r.measure==="calibration");
    html("b",fmt(100*median(rates.map(r=>r.value)),1),read);
    html("span","percentage points of calibration error on classification tasks, the median across "+count(rates.length,"model")+".",read);
  }else if(phase==="A2"&&keys.includes("validity")){
    const valid=rows.filter(r=>r.measure==="validity");
    html("b",pct(median(valid.map(r=>r.value))),read);
    html("span","median rate of following a meaning reversal among "+count(valid.length,"model")+" with complete coverage.",read);
  }else{
    html("b",showVal(median(rows.filter(r=>r.measure===keys[0]).map(r=>r.value)),keys[0]),read);
    html("span",phase==="A3"?"median correlation between distances in text embeddings and distances between answers.":"median across models for "+titleOf(keys[0]).toLowerCase()+".",read);
  }
  const picked=loadLabel("focus",models,"");
  const header=node(card,"metric-row metric-hdr");
  for(const s of ["Measure","Range across models",picked?"Selected":"Median"])html("span",s,header);
  for(const key of keys){
    const points=rows.filter(r=>r.measure===key),values=points.map(r=>r.value);
    if(!points.length)continue;
    const lo=Math.min(...values),hi=Math.max(...values),m=median(values);
    const b=button(card,undefined,()=>goTo("behaviour",{phase,measure:key,detail:"measure",focus:picked}),"metric-row");
    b.title=helpOf(key);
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
    html("strong",showVal(picked?val(picked,key):m,key),b);
  }
  const detail={
    A1:"AUC measures how well answers separate classes. Outcome order measures how well they rank numerical outcomes. Calibration error is the average gap between confidence and accuracy within confidence bands.",
    A2:"Meaning reversals should change the preferred option. The other three tests measure unwanted probability movement beyond a repeat run. A dash means incomplete coverage.",
    A3:"A text encoder compares content. A decision model compares possible answers to one question. High alignment means they group texts similarly. Either can capture information the other misses."
  };
  html("small",detail[phase],card);
  html("p","Dots show model averages on each measure’s own scale. The vertical line marks the median. Select a row for details.",card,"chart-tip");
  const bottom=node(card,"compare-picker");
  choose(bottom,"find-model","Highlight",[["","All models"],...entries(models,label)],picked,focus=>setState({focus}));
  button(bottom,"Explore "+groups[phase].name.toLowerCase()+" →",()=>goTo("behaviour",{phase,focus:picked}),"link");
}

// A change is one paired score difference for a dataset and a fixed tabular predictor.
// Give each dataset equal weight even if a future release has unequal predictor coverage.
function gainBreakdown(rows){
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
  const head=heading(card,"Group B   /   Prediction gains","How much do answers add to each baseline?");
  const scope=loadLabel("subset",["all","classification","regression"]);
  const predictor=loadLabel("over",distinct(data.map(r=>r.predictor)),"all");
  const rows=data.filter(r=>(scope==="all"||(scope==="regression")===(r.metric==="r2"))&&(predictor==="all"||predictor===r.predictor));
  exportRows(head,rows,"complements");
  const fields=node(card,"b-options");
  segment(fields,"Task family",[["all","All tasks"],["classification","Classification"],["regression","Regression"]],scope,
    subset=>setState({subset}));
  if(!rows.length){html("p","No comparisons for these tasks.",card);return;}
  const options=distinct(rows.map(r=>r.evaluation));
  const selected=loadLabel("outcome",options,options.includes("B3")?"B3":options.at(-1));
  const describe={B1:"structured inputs",B2:"generic E5 embeddings",B3:"fine-tuned E5 embeddings"};
  const gains=Object.fromEntries(options.map(k=>[k,gainBreakdown(rows.filter(r=>r.evaluation===k))]));
  const g=gains[selected],read=node(card,"lead-stat");
  html("b",g.higher+" / "+g.n,read);
  html("span","dataset–predictor pairs gained more than 0.001 after adding answers to "+describe[selected]+".",read);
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
  html("small","All baselines use structured columns and text availability. B2 adds a generic text encoder and B3 uses one fine-tuned on training labels. Each change is the median across "+rows[0].models+" models, averaged over predictors and then datasets.",card);
  html("p","Select a baseline to see how often scores improve. AUC measures classification and R² measures regression.",card,"chart-tip");
  const bottom=node(card,"compare-picker");
  choose(bottom,"find-predictor","Predictor",[["all","All predictors"],...entries(distinct(data.map(r=>r.predictor)),learner)],predictor,over=>setState({over}));
  button(bottom,"Inspect "+selected+" by dataset →",()=>goTo("gains",{mode:"map",subset:scope,predictor,outcome:selected}),"link");
}
function modelChoice(){
  const n=scoreByModel.get(ranked[0])?.datasets;
  const paths=matchedRanks(D.paired_gains,ranked,preds,n);
  const timed=costScores("utility"),best=efficientSet(timed);
  if(!paths.length&&!best.length)return;
  const pair=node(root,"choice-grid");
  if(paths.length){
    const card=node(pair,"card choice");
    heading(card,"B1   /   Matched tasks","Does the same model lead for every predictor?");
    html("p","We rank the decision models by how much of the remaining gap to a perfect score they close on the same "+count(n,"dataset")+".",card);
    for(const [i,p] of preds.entries()){
      const top=paths.filter(r=>r.places[i]===1);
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
    html("p","Choose a time budget to find the largest share of the gap closed among "+count(timed.length,"model")+". B200 time covers feature extraction only.",card);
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
  const lead=banner("Research findings","What can a decision model tell us from text?",
    "The model reads a row’s text and a question about the target. It sees no training labels. We study its answer probabilities and test what they add to a tabular predictor.");
  scopeLinks(lead);
  if(!models.length){html("p","This release contains no measured decision models.",root,"note");return;}
  const two=node(root,"study-results");
  if(D.behaviour.length)answerDistribution(node(two,"card evidence-a"));
  if(D.complements?.length)complementSummary(node(two,"card beyond"));
  rankAgreementPanel();
  modelChoice();
  if(D.label_budget?.length)budgetPanel(node(root,"card budget-summary"),true);
  if(fieldEffects.length)fieldPanel(node(root,"card field-summary"),true);
  const foot=node(root,"context-foot");
  html("p","MulTaBench selected tables where text already helps and adapting the text encoder improves prediction. These results describe that setting.",foot);
  button(foot,"Explore the datasets →",()=>goTo("datasets"),"link");
}
