function gains(){
  intro("Prediction gains","When does a tabular predictor benefit from the answers?",
    "Keep the predictor and held-out rows fixed. Add decision probabilities to structured inputs and text availability, first alone and then alongside generic or fine-tuned text embeddings.");
  // Group by research question. The URL still selects one concrete comparison.
  const views=[
    ["map","By dataset",D.complements?.length],
    ["averages","Compare input types",D.context_scores?.length],
    ["matrix","Across predictors",ranked.length],
    ["paired","One predictor",sensitivity.length],
    ["context","One dataset · incl. native text",D.context_scores?.length],
    ["budget","Training size",D.label_budget?.length],
    ["columns","Text fields",fieldEffects.length]
  ];
  const available=views.filter(([, ,show])=>show);
  if(!available.length){html("p","No paired scores in this snapshot.",root,"note");return;}
  const mode=loadLabel("mode",available.map(x=>x[0]));
  const topics=[
    ["Added value",["map","averages","context"]],
    ["Model choice",["matrix","paired"]],
    ["Training size",["budget"]],
    ["Text fields",["columns"]]
  ].map(([label,ids])=>[label,ids.map(id=>available.find(v=>v[0]===id)).filter(Boolean)])
    .filter(([,items])=>items.length);
  const current=topics.find(([,items])=>items.some(v=>v[0]===mode))[1];
  const switchView=mode=>setState({mode,sort:"",units:""});
  segment(root,"Prediction question",topics.map(([title,items])=>[items[0][0],title]),current[0][0],switchView);
  if(current.length>1){
    const choices=node(root,"details-nav");
    segment(choices,"Comparison detail",current,mode,switchView);
  }
  const card=node(root,"card");
  if(mode==="map"){gainMap(card);return;}
  if(mode==="budget"){budgetPanel(card);return;}
  if(mode==="columns"){fieldPanel(card);return;}
  if(mode==="matrix"){matrix(card);return;}
  if(mode==="averages"){inputComparison(card,false,state.focus);return;}
  const source=mode==="paired"?sensitivity:D.context_scores;
  const controls=node(card,"controls"),ids=distinct(source.map(r=>r.dataset));
  const d=loadLabel("data",ids),choices=distinct(source.filter(r=>r.dataset===d&&r.evaluation!=="B4"&&r.predictor).map(r=>r.predictor));
  const p=loadLabel("predictor",choices,choices.includes("catboost")?"catboost":choices[0]);
  selectDataset(controls,"g-data",ids,d,data=>setState({data}),false);
  if(choices.length)choose(controls,"g-predictor","Predictor",entries(choices,learner),p,predictor=>setState({predictor}));
  const metric=taskMetric(meta.get(d)?.task);
  if(mode==="context"){contextPanel(card,controls,d,p,metric);return;}
  const all=sensitivity.filter(r=>r.dataset===d&&r.predictor===p),allRelative=all.some(r=>finite(r.relative));
  const rows=all.sort((a,b)=>b.raw_gain-a.raw_gain);
  const title=heading(card,dataName(d),metric+" · "+learner(p),"Five-fold means. Each row compares the same predictor with and without that model’s decision features.");
  exportRows(title,rows,"paired");
  const bound=Math.max(.001,...rows.map(r=>Math.abs(r.raw_gain)));
  const hasLoss=rows.some(r=>r.raw_gain<0);
  table(card,["Decision model","Baseline","With answers","Change","Δ "+metric,"Gap closed",...(allRelative?["Relative"]:[])],rows,
    r=>[(cell,line)=>{modelButton(r.component)(cell);if(state.focus===r.component)line.classList.add("focused");},ordinary(r.baseline),ordinary(r.score),
      cell=>strip(cell,r.raw_gain,hasLoss?-bound:0,bound,[],r.raw_gain<0?"var(--loss)":"var(--accent)"),
      cell=>html("b",delta(r.raw_gain,4),cell,r.raw_gain<0?"loss":"gain"),pct(r.gain),...(allRelative?[pct(r.relative)]:[])],"paired");
  if(rows.some(r=>!finite(r.gain)))
    html("p",D.minimum_gap===0?"A baseline of 1 leaves no gap to close. Compare the raw differences instead.":
      "The remaining gap is below this release’s threshold. Compare the raw differences instead.",card,"note");
  if(allRelative)html("p","Relative scores place the gain between the lowest and highest gain in this fixed comparison, from 0% to 100%. A high relative score can still represent a small change.",card,"fine");
  button(card,"Compare other ways to use text →",()=>setState({mode:"context"}),"link");
}
function matrix(card){
  const toolbar=node(card,"controls");
  const sort=loadLabel("sort",["utility",...preds]);
  const checks=baseOrder.map(id=>scoreByModel.get(id)).filter(r=>finite(r?.utility)&&finite(r?.median_dataset_lift));
  const options=[["raw","Gap closed"],["rank","Ranks"],["paths","Rank paths"],["relative","Normalised"]];
  if(checks.length)options.push(["sensitivity","Sensitivity"]);
  const unit=loadLabel("units",options.map(([id])=>id));
  const relative=unit==="relative";
  segment(toolbar,"Matrix display",options,unit,units=>setState({units,sort:""}));
  if(unit==="sensitivity"){
    const columns=[["utility","Overall"],["median_dataset_lift","Median dataset"]];
    if(checks.some(r=>finite(r.lift_without_linear)))columns.push(["lift_without_linear","Without linear"]);
    const title=heading(card,"","How much does the average depend on the predictor or dataset?",
      "Overall averages the predictors within each dataset, then gives each dataset equal weight. The median shows the middle dataset instead."+
      (columns.length>2?" The last column repeats the mean without linear or logistic regression, using exactly the same datasets.":"")+
      " These checks leave the published ranks unchanged.");
    const key=loadLabel("sort",columns.map(([k])=>k));
    choose(toolbar,"order-check","Order by",columns,key,sort=>setState({sort}));
    checks.sort((a,b)=>(b[key]??-Infinity)-(a[key]??-Infinity));
    exportRows(title,checks.map(r=>({component:r.component,datasets:r.datasets,
      ...Object.fromEntries(columns.map(([k])=>[k,r[k]]))})),"lift-sensitivity");
    table(card,["Decision model","Datasets",...columns.map(([,t])=>t)],checks,
      r=>[modelButton(r.component),r.datasets,...columns.map(([k])=>pct(r[k]))],"matrix sensitivity");
    tailMessage(card,D.paired_gains.filter(r=>preds.includes(r.predictor)),checks.map(r=>r.component));
    return;
  }
  if(unit==="paths"){rankPaths(card);return;}
  if(!relative)choose(toolbar,"sort-gain","Order by",[["utility","Overall lift"],...entries(preds,learner)],sort,sort=>setState({sort}));
  const explanation=relative?
    "Within a task and predictor, 0 marks the smallest gain and 100 the largest in the fixed comparison set. This secondary score is sensitive to the reference models.":
    "Lift is the share of the remaining gap to 1 that the answers close. Each predictor column uses its own eligible tasks. Overall lift weights datasets equally and requires every designated predictor.";
  const title=heading(card,"",relative?"How do models compare on a relative scale?":"Does the choice of predictor matter?",explanation);
  const gain=(id,pred)=>D.predictor_matrix.find(r=>r.component===id&&r.predictor===pred);
  const rows=baseOrder.map(id=>({id,utility:val(id,"utility"),relative:scoreByModel.get(id)?.relative_score,
    ...Object.fromEntries(preds.map(p=>[p,gain(id,p)?.gain]))}));
  const order=relative?"relative":sort;
  rows.sort((a,b)=>(b[order]??-Infinity)-(a[order]??-Infinity));
  exportRows(title,rows,"predictors");
  const places=Object.fromEntries(["utility",...preds].map(k=>[k,rankOf(rows,k,false)]));
  const cell=(r,k)=>td=>{
    const v=r[k];if(!finite(v)){td.textContent="—";return;}
    const place=places[k].get(r.id);
    td.textContent=unit==="rank"?"#"+place:pct(v);
    const tint=v<0?"var(--loss) 18%":"var(--accent) "+(4+24*(1-(place-1)/places[k].size))+"%";
    td.style.background="color-mix(in srgb,"+tint+",var(--paper))";
    if(v<0)td.style.fontWeight="700";
    const n=k==="utility"?scoreByModel.get(r.id)?.datasets:gain(r.id,k)?.datasets;
    td.title=label(r.id)+" · "+pct(v)+" · "+count(n,"dataset");
  };
  const costColumn=!mixedTime&&rows.some(r=>finite(val(r.id,"cost")));
  if(relative)table(card,["Decision model","Relative score / 100","Gap closed",...(costColumn?[costName]:[])],rows,r=>[
    modelButton(r.id),finite(r.relative)?fmt(100*r.relative,1):"—",pct(r.utility),...(costColumn?[showVal(val(r.id,"cost"),"cost")]:[])]);
  else table(card,["Decision model","Overall",...preds.map(learner)],rows,r=>[modelButton(r.id),cell(r,"utility"),...preds.map(p=>cell(r,p))],"matrix");
  const coverageRange=key=>{
    const counts=rows.filter(r=>finite(r[key])).map(r=>key==="utility"?
      scoreByModel.get(r.id)?.datasets:gain(r.id,key)?.datasets).filter(finite);
    if(!counts.length)return "—";
    const low=Math.min(...counts),high=Math.max(...counts);
    return low===high?String(low):low+"–"+high;
  };
  if(!relative)html("p","Stronger teal marks higher ranks within a column. Orange marks a loss. Linear uses logistic regression for classification. Eligible datasets · Overall "+coverageRange("utility")+" · "+
    preds.map(p=>learner(p)+" "+coverageRange(p)).join(" · ")+".",card,"fine");
  for(const p of preds){
    const losses=rows.filter(r=>finite(r[p])&&r[p]<0);
    if(!losses.length)continue;
    const block=more(card,"Inspect average losses with "+learner(p));
    for(const row of losses){
      const parts=D.paired_gains.filter(r=>r.component===row.id&&r.predictor===p&&finite(r.gain)).sort((a,b)=>a.gain-b.gain);
      if(!parts.length)continue;
      html("p",label(row.id)+" averages "+pct(row[p])+" across tasks. The median is "+pct(median(parts.map(z=>z.gain)))+
        ". The largest loss is on "+dataName(parts[0].dataset)+" ("+taskMetric(meta.get(parts[0].dataset)?.task)+
        " from "+fmt(parts[0].baseline)+" to "+fmt(parts[0].score)+").",block);
      button(block,"Open this comparison →",()=>setState({mode:"paired",predictor:p,data:parts[0].dataset,focus:row.id}),"link");
    }
  }
  if(D.rank_agreement.length){
    const block=more(card,"How similar are the model rankings?");
    html("p","Kendall’s τ is 1 when the two predictors order all decision models identically, and −1 for reversed rankings.",block);
    table(block,["Predictor","Compared with","Kendall’s τ","Models"],D.rank_agreement,
      r=>[learner(r.predictor_a),learner(r.predictor_b),fmt(r.kendall_tau),r.models]);
  }
  const method=more(card,"How to read gap closed alongside raw scores");
  html("p","We divide the score change by 1 minus the baseline. A gain of 0.05 over 0.80 closes 25% of the gap. A gain of just 0.005 over 0.98 closes the same fraction. "+(D.minimum_gap?"This release requires a gap of at least "+D.minimum_gap+".":"All positive gaps count. At a perfect score the fraction is undefined."),method);
  for(const id of distinct(D.paired_gains.filter(r=>finite(r.baseline)&&(D.minimum_gap?1-r.baseline<D.minimum_gap:r.baseline>=1)).map(r=>r.dataset))){
    button(method,"Inspect "+dataName(id)+" →",()=>setState({mode:"paired",data:id,predictor:D.paired_gains.find(r=>r.dataset===id&&!finite(r.gain))?.predictor}),"link");
  }
}
function contextPanel(card,controls,d,p,metric){
  const rows=(D.context_scores||[]).filter(r=>r.dataset===d&&(r.evaluation==="B4"||r.predictor===p));
  const opts=distinct(rows.filter(r=>r.kind==="decision").map(r=>r.component));
  const id=loadLabel("focus",opts,baseOrder.find(c=>opts.includes(c)));
  if(opts.length)choose(controls,"g-model","Decision model",entries(opts,label),id,focus=>setState({focus}));
  const group=rows.filter(r=>r.kind!=="decision"||r.component===id);
  const scores=group.filter(r=>r.evaluation!=="B4"&&r.evaluation!=="B6");
  const base=scores.find(r=>r.arm==="non_text")?.value;
  const methods={
    non_text:"Baseline with text availability",structured_only:"Structured columns only",
    non_text_plus_both:"Together and separately",non_text_plus_per_column:"Each text field separately",
    non_text_plus_joint:"All text fields together",non_text_plus_both_plus_frozen_e5:"Both + frozen E5-small",
    non_text_plus_tar_plus_both:"Both + fine-tuned E5-small",non_text_plus_frozen_e5:"Frozen embedding",
    non_text_plus_tar:"Embedding",non_text_plus_supervised_probe:"Supervised probe"
  };
  const display=r=>{
    const rep=r.kind==="decision"||r.kind==="predictor"?"":" · "+embeddingName(r.component);
    const v=r.kind==="decision"||!r.variant?"":" · "+(r.variant.includes("joint")?"together":"per field");
    return (methods[r.arm]||asText(r.arm))+rep+v;
  };
  const hdr=heading(card,dataName(d),metric+" · "+(p?learner(p):"Native text systems"),"Compare different ways to encode the same text. Decision features combine answers for each field separately and for all fields together.");
  exportRows(hdr,group,"context");
  if(id){
    const inputs=inputRows(scores,[meta.get(d)],p,id,"e5_small_v2",true);
    const matches=incrementalGains(inputs,[meta.get(d)]).map(m=>m.points[0]?{
      name:m.caption,before:m.points[0].a,after:m.points[0].b,change:m.points[0].gain}:null).filter(Boolean);
    const answer=inputs.find(r=>r.group==="answer");
    if(answer&&finite(base)&&finite(answer.score))matches.unshift({name:"Structured + text availability",before:base,
      after:answer.score,change:answer.score-base});
    if(matches.length){
      html("h3","What changes when we add "+label(id)+" answers?",card);
      table(card,["Text already available","Without answers","With answers","Δ "+metric],matches,r=>[
        r.name,ordinary(r.before),ordinary(r.after),cell=>html("b",delta(r.change,4),cell,r.change<0?"loss":"gain")]);
      html("p","The two embedding baselines use the same per-field E5-small features as the combined inputs below.",card,"fine");
    }
  }
  for(const [name,list] of [["How the text is presented",scores.filter(r=>r.evaluation==="B1")],
    ["Frozen representations",scores.filter(r=>r.evaluation==="B2")],["Representations trained with labels",scores.filter(r=>r.evaluation==="B3")]]){
    if(!list.length)continue;
    html("h3",name,card);
    table(card,["Inputs",metric,"Δ vs baseline"],list,r=>[display(r),ordinary(r.value),
      cell=>{if(r.arm==="non_text"||!finite(base))cell.textContent="—";else html("b",delta(r.value-base,4),cell,r.value<base?"loss":"gain");}]);
  }
  const systems=group.filter(r=>r.evaluation==="B4"),omit=group.filter(r=>r.evaluation==="B6");
  if(systems.length){
    const pairs=nativePairs(group,[meta.get(d)],id);
    const havePair=pairs.some(r=>finite(r.after));
    html("h3","Predictors that read text directly",card);
    html("p",havePair?"Each change compares the same text-aware system with and without answers from "+label(id)+".":"These systems change the predictor as well as how it reads text. Their scores provide context for this task.",card);
    table(card,["System",metric,...(havePair?["With answers","Change"]:[])],pairs,r=>[learner(r.predictor),ordinary(r.before),
      ...(havePair?[ordinary(r.after),delta(r.change,4)]:[])]);
  }
  const separate=group.find(r=>r.arm==="non_text_plus_per_column")?.value;
  if(omit.length&&finite(separate)){
    const block=more(card,"What happens if we omit one text field?");
    html("p","Here the reference uses each field separately. A negative change means the predictor lost accuracy when the field was removed.",block);
    table(block,["Omitted field",metric,"Δ vs all separate fields"],omit,r=>{
      const i=Number(r.variant?.split("_").at(-1));
      return [meta.get(d)?.fields?.[i]||asText(r.variant),ordinary(r.value),delta(r.value-separate,4)];
    });
  }
}
