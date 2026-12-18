// Benchmark findings use the full roster. Choosing two models is a separate view.
function answerDistribution(card){
  const axesByGroup=Object.entries(groups).map(([id,g])=>[id,g.keys.filter(k=>scoreKeys.includes(k))])
    .filter(([,keys])=>keys.length);
  if(!axesByGroup.length)return;
  const phase=loadLabel("insight",axesByGroup.map(([id])=>id));
  const keys=axesByGroup.find(([id])=>id===phase)[1];
  const head=heading(card,"A   /   Model behaviour",{
    A1:"Can the answers distinguish outcomes?",A2:"Do models react to the right changes?",A3:"Do similar texts get similar answers?"
  }[phase]);
  const rows=keys.flatMap(k=>models.map(component=>({component,measure:k,value:val(component,k),
    tasks:axisRow(component,k)?.expected_datasets})).filter(r=>finite(r.value)));
  exportRows(head,rows,"answer-distributions");
  segment(card,"Behaviour summary",axesByGroup.map(([id])=>[id,id+" · "+({A1:"Quality",A2:"Robustness",A3:"Similarity"})[id]]),
    phase,insight=>setState({insight}));
  const read=node(card,"lead-stat");
  if(phase==="A1"&&keys.includes("binary_auc")&&keys.includes("multiclass_auc")){
    const both=models.filter(id=>finite(val(id,"binary_auc"))&&finite(val(id,"multiclass_auc")));
    const n=both.filter(id=>val(id,"binary_auc")>.5&&val(id,"multiclass_auc")>.5).length;
    html("b",both.length?n+" / "+both.length:"—",read);
    html("span","models have mean AUC above 0.5 on both binary and multiclass tasks. They see only the text and the question.",read);
  }else if(phase==="A2"&&keys.includes("validity")){
    const valid=rows.filter(r=>r.measure==="validity");
    html("b",pct(median(valid.map(r=>r.value))),read);
    html("span","median rate of following a meaning reversal among "+count(valid.length,"model")+" with complete coverage.",read);
  }else{
    html("b",showVal(median(rows.filter(r=>r.measure===keys[0]).map(r=>r.value)),keys[0]),read);
    html("span",phase==="A3"?"median correlation between distances in text embeddings and distances between answers.":"median across models for "+titleOf(keys[0]).toLowerCase()+".",read);
  }
  const header=node(card,"metric-row metric-hdr");
  for(const s of ["Measure","Range across models","Median"])html("span",s,header);
  for(const key of keys){
    const values=rows.filter(r=>r.measure===key).map(r=>r.value);
    if(!values.length)continue;
    const lo=Math.min(...values),hi=Math.max(...values),m=median(values);
    const b=button(card,undefined,()=>goTo("behaviour",{phase,measure:key,detail:"measure"}),"metric-row");
    b.title=helpOf(key);
    html("span",titleOf(key)+(phase==="A3"?"":lower(key)?" ↓":" ↑"),b);
    const range=html("span",undefined,b,"metric-range");
    html("span",showVal(lo,key),range);
    const track=html("span",undefined,range,"dot-track");
    for(const x of values){
      const dot=html("i",undefined,track);
      dot.style.left=lo===hi?"50%":100*(x-lo)/(hi-lo)+"%";
    }
    const mid=html("em",undefined,track);
    mid.style.left=lo===hi?"50%":100*(m-lo)/(hi-lo)+"%";
    html("span",showVal(hi,key),range);
    html("strong",showVal(m,key),b);
  }
  if(phase==="A3")html("p","A general encoder groups texts by content. A decision model can group them by what matters to the question. A higher correlation means the two agree more closely.",card);
  const detail={
    A1:"Outcome order is Spearman correlation for regression. Calibration error measures the gap between confidence and accuracy. Each dot is one model.",
    A2:"Meaning should change the preferred option. The other three rows measure unwanted probability movement beyond a repeat run.",
    A3:"Compare nearest neighbours and all pairs against chance in Group A."
  };
  html("small",detail[phase]+" Each row has its own scale. Select a measure for details.",card);
  button(card,"Explore "+groups[phase].name.toLowerCase()+" →",()=>goTo("behaviour",{phase}),"link");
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
  const head=heading(card,"B   /   Prediction gains","How much do answers add to each baseline?");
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
  html("span","dataset–predictor pairs gained more than 0.001 when we added answers to "+describe[selected]+".",read);
  const columns=scope==="all"?[["auc","Δ AUC"],["r2","Δ R²"]]:scope==="classification"?[["auc","Δ AUC"]]:[["r2","Δ R²"]];
  const tbl=node(card,"gains-summary");tbl.style.setProperty("--units",columns.length);
  const hdr=node(tbl,"change-line metric-hdr");
  for(const s of ["Baseline","Comparisons",...columns.map(([,title])=>title)])html("span",s,hdr);
  for(const k of options){
    const a=gains[k],row=button(tbl,undefined,()=>setState({outcome:k}),"change-line");
    row.setAttribute("aria-pressed",k===selected);row.dataset.control="over-"+k;
    html("span",labels[k],row);
    const line=html("span",undefined,row,"outcomes");
    for(const key of ["higher","tied","lower"])html("i",undefined,line,key).style.width=100*a[key]/a.n+"%";
    row.title=k+" · "+a.higher+" higher, "+a.tied+" within ±0.001, "+a.lower+" lower";
    row.setAttribute("aria-label",row.title+" · "+labels[k]+columns.map(([key,unit])=>" · "+unit+" "+delta(a[key],4)).join(""));
    for(const [key] of columns)html("strong",delta(a[key],4),row);
  }
  const legend=node(card,"result-key");
  for(const [key,words] of [["higher","higher"],["tied","within ±0.001"],["lower","lower"]])
    html("span",g[key]+" "+words,legend,key);
  const bottom=node(card,"compare-picker");
  choose(bottom,"find-predictor","Predictor",[["all","All predictors"],...entries(distinct(data.map(r=>r.predictor)),learner)],predictor,over=>setState({over}));
  button(bottom,"Compare inputs →",()=>goTo("gains",{mode:"averages",family:scope,predictor}),"link");
  html("small","Each baseline includes structured inputs and text availability. E5-small is either generic or fine-tuned on the training labels. Changes use the median across "+rows[0].models+" models, averaged over predictors and then datasets.",card);
}
function findings(){
  const lead=banner("Findings","How do decision models read text, and when do their answers help?",
    "A question names the target. The model reads the text and assigns probabilities to the answers without seeing any training labels. We test what those probabilities add, even alongside fine-tuned text embeddings.");
  scopeLinks(lead);
  if(!models.length){html("p","This release contains no measured decision models.",root,"note");return;}
  const two=node(root,"study-results");
  if(D.behaviour.length)answerDistribution(node(two,"card evidence-a"));
  if(D.complements?.length)complementSummary(node(two,"card beyond"));
  rankAgreementPanel();
  if(fieldEffects.length)fieldPanel(node(root,"card field-summary"),true);
  const foot=node(root,"context-foot");
  html("p","MulTaBench selected tables where text already helps and adapting the text encoder improves prediction. These results describe that setting.",foot);
  button(foot,"Explore the datasets →",()=>goTo("datasets"),"link");
}
