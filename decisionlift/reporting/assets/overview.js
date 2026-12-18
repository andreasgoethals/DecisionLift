// The same exploratory contrast as the framework notebook. No rank or eligibility changes.
function rankAgreementPanel(){
  const data=D.within_task_links||[];
  if(!data.length)return;
  const card=node(root,"card association-card");
  const head=heading(card,"Linking A and B   /   Exploratory","Do better answers make better features?",
    "Within each dataset and predictor, we rank "+data[0].models+" models twice. We compare the ranking on each behaviour with the ranking by added predictive value.");
  const filter=node(card,"controls");
  const choices=distinct(data.map(r=>r.predictor));
  const predictor=loadLabel("linkpred",choices,"all");
  choose(filter,"link-predictor","Predictor",[["all","All predictors"],...entries(choices,learner)],predictor,linkpred=>setState({linkpred}));
  const tasks=distinct(data.map(r=>r.dataset));
  const dataset=loadLabel("linkdata",tasks,"all");
  choose(filter,"link-dataset","Dataset",[["all","All datasets"],...entries(tasks,dataName)],dataset,linkdata=>setState({linkdata}));
  const subset=data.filter(p=>(predictor==="all"||p.predictor===predictor)&&(dataset==="all"||p.dataset===dataset));
  exportRows(head,subset,"within-task-correlations");
  const rows=node(card,"association-grid");
  const grid=node(rows,"link-table");
  const hdr=node(grid,"link-band band-head");
  for(const name of ["Measure · tasks","Structured","With generic E5","With fine-tuned E5"])html("span",name,hdr);
  for(const axis of [...groups.A1.keys,...groups.A2.keys]){
    const ms=subset.filter(p=>p.axis===axis);
    if(!ms.length)continue;
    const ids=distinct(ms.map(p=>p.dataset));
    const band=button(grid,undefined,()=>goTo("behaviour",{phase:groups.A1.keys.includes(axis)?"A1":"A2",
      measure:axis,detail:"measure",data:dataset==="all"?"":dataset}),"link-band");
    const title=html("span",titleOf(axis),band);
    html("small"," · "+ids.length,title);
    for(const k of ["B1","B2","B3"]){
      const rho=mean(ids.map(id=>mean(ms.filter(p=>p.dataset===id).map(p=>p[k]))));
      const cell=html("b",delta(rho,2),band);
      cell.style.background="color-mix(in srgb, "+(rho>=0?"var(--accent)":"var(--violet)")+" "+Math.abs(rho)*34+"%,var(--paper))";
    }
    band.title=helpOf(axis)+" Open this measure in Group A.";
  }
  const read=node(rows,"read-link");
  const order=["binary_auc","multiclass_auc","regression_rho"];
  const matched=order.map(axis=>{
    const a=subset.filter(p=>p.axis===axis);
    return mean(distinct(a.map(p=>p.dataset)).map(d=>mean(a.filter(p=>p.dataset===d).map(p=>p.B3))));
  });
  const sensitivity=subset.filter(p=>p.axis==="stability");
  const shift=mean(distinct(sensitivity.map(p=>p.dataset)).map(d=>mean(sensitivity.filter(p=>p.dataset===d).map(p=>p.B3))));
  if(matched.every(v=>finite(v)&&v>.5)&&finite(shift)&&Math.abs(shift)<.2){
    html("h3","Outcome ranking stands out",read);
    html("p","With fine-tuned embeddings, the correlations for separating or ordering outcomes range from "+delta(Math.min(...matched),2)+" to "+delta(Math.max(...matched),2)+". For rewording sensitivity the correlation is "+delta(shift,2)+".",read);
  }else html("h3","How to read the ranks",read);
  html("p","Positive · Larger values go with larger gains. For AUC, this means better discrimination tends to help.",read,"positive-link");
  html("p","Negative · Smaller values go with larger gains. For error and sensitivity, this favours more reliable answers.",read,"negative-link");
  html("p","Near zero · The rankings have little agreement. Click a measure to inspect it in Group A.",read);
  html("small","Mean Spearman ρ, from −1 to +1. We average predictors first, then tasks with complete model scores. Discrimination and calibration require outcomes. These patterns alone cannot tell us which model to choose in advance.",card);
}

// The two destinations use the same probabilities. The line art is decorative.
function studyTile(b,id,name){
  const first=id==="behaviour";
  html("span",first?"A":"B",b,"group-id");
  const desc=html("span",undefined,b,"study-name");
  html("b",name,desc);
  html("span",first?"Quality, robustness and similarity":"Value beyond text embeddings",desc);
  const figure=el("svg",{viewBox:"0 0 270 106",preserveAspectRatio:"xMaxYMid slice",class:"filaments","aria-hidden":"true"},b);
  for(let i=0;i<22;i++){
    const u=i/21;
    const d=first?
      "M -10 "+(65+u*50)+" C 95 "+(156-u*185)+" 114 "+(18+u*151)+" 227 "+(64-u*33)+" S 265 20 294 -12":
      "M -10 "+(99-u*37)+" C 100 "+(33+u*142)+" 138 "+(138-u*158)+" 217 "+(55+u*12)+" S 274 42 310 -27";
    el("path",{d,fill:"none",stroke:"currentColor","stroke-width":i%5===0?1.2:.75,opacity:.26+.42*u},figure);
    if(i%3===0){
      const dot=el("path",{d,fill:"none",class:"pulse",stroke:"currentColor","stroke-width":3,
        "stroke-dasharray":"1 670","stroke-linecap":"round"},figure);
      dot.style.animationDelay=-i*.73+"s";
    }
  }
  html("i","↗",b).setAttribute("aria-hidden","true");
}
function banner(tag,title,message){
  const outer=node(root,"mast "+page);
  const copy=node(outer,"mast-copy");
  html("h1",title,copy);
  html("p",message,copy);
  return outer;
}
function scopeLinks(box){
  const scope=node(box,"scope");
  for(const [n,word,dest] of [[models.length,"Decision models","behaviour"],[catalogue.length,"Datasets","datasets"],[preds.length,"Predictors","gains"]]){
    if(!n)continue;
    const b=button(scope,undefined,()=>goTo(dest));
    html("strong",n,b);html("span",word,b);html("i","↗",b).setAttribute("aria-hidden","true");
  }
}
// Annotated strip plots. Each dot is a model, and every row has its own labelled units.
function behaviourSummary(box,focus,peer){
  const head=heading(box,"Group A   /   Model behaviour","What can we tell from the answers?");
  const pick=node(box,"controls comparePair");
  const pool=baseOrder.filter(id=>groups.A1.keys.some(k=>finite(val(id,k))));
  if(!pool.length){html("p","No complete answer quality measures.",box);return;}
  if(!pool.includes(focus))focus=pool[0];
  if(!pool.includes(peer)||peer===focus)peer=pool.find(c=>c!==focus);
  const changePair=(id,other)=>{
    const x=state.x;
    const keep=!x||[id,other].filter(Boolean).every(c=>finite(val(c,x)));
    setState({focus:id,peer:other,x:keep?x:""});
  };
  choose(pick,"first-answers","●   Model",entries(pool,label),focus,id=>changePair(id,id===peer?focus:peer));
  const rest=pool.filter(x=>x!==focus);
  if(rest.length)choose(pick,"second-answers","■   Compare with",entries(rest,label),peer,id=>changePair(focus,id));
  const rows=[];
  for(const [phase,g] of Object.entries(groups)){
    const axes=g.keys.filter(k=>scoreKeys.includes(k));
    if(!axes.length)continue;
    const sub=node(box,"diagnostic");
    html("span",phase+"   "+g.name,sub);
    for(const k of axes){
      const values=models.map(id=>val(id,k)).filter(finite);
      const [lo,hi]=extent(values,.08);
      const line=button(box,undefined,()=>goTo("behaviour",{phase,measure:k,focus,peer}),"dotLine");
      line.title=helpOf(k);
      const caption=titleOf(k)+(phase==="A3"?"":lower(k)?" ↓":" ↑");
      html("span",caption,line);
      const rail=node(line,"population");
      const mark=(id,cls)=>{
        const value=val(id,k);
        if(!finite(value))return;
        const dot=html("i",undefined,rail,cls);
        dot.style.left=100*(value-lo)/(hi-lo)+"%";
        dot.title=label(id)+" · "+showVal(value,k);
        rows.push({group:phase,measure:k,model:label(id),value});
      };
      for(const id of models)if(id!==focus&&id!==peer)mark(id,"");
      mark(peer,"reference");mark(focus,"primary");
      html("b",showVal(val(focus,k),k),line,"one");
      html("b",showVal(val(peer,k),k),line,"two");
    }
  }
  exportRows(head,rows,"behaviour-comparison");
  const connection=D.matched_associations?.find(r=>r.axis==="stability");
  if(connection&&Math.abs(connection.rho)<.15)html("div","Rewording sensitivity has little association with lift (ρ = "+
    fmt(connection.rho,2)+" across "+connection.models+" models).",box,"annotation");
  html("p","Each row spans the measured models on its own scale. Arrows mark the favourable direction. A dash means incomplete coverage. Choose a row for datasets and intervals.",box,"fine");
  button(box,"Explore model behaviour →",()=>goTo("behaviour",{focus}),"link");
}
function pairedOverview(focus,peer){
  if(!D.behaviour.length||!D.context_scores?.length)return;
  const first=node(root,"pairGrid");
  behaviourSummary(node(first,"card pillar behaviour"),focus,peer);
  inputComparison(node(first,"card pillar gains"),true,focus,peer);
}
function robustnessOverview(box,chosen){
  const axes=groups.A2.keys.filter(k=>scoreKeys.includes(k));
  if(axes.length<2)return;
  const card=node(box,"card robustnessGrid");
  const rows=models.map(id=>({id,...Object.fromEntries(axes.map(k=>[k,val(id,k)]))}));
  const order=loadLabel("lens",axes,chosen);
  const controls=node(card,"controls matrix-sort");
  const head=heading(card,"All datasets   /   A2","When should an answer change?",
    "Following a reversed meaning is desirable. Rewording or reordering the same information should move the probabilities as little as possible.");
  choose(controls,"order-tests","Sort by",entries(axes,titleOf),order,lens=>setState({lens}));
  const hdr=axes.map(k=>th=>{
    const b=button(th,titleOf(k)+(lower(k)?" ↓":" ↑"),()=>setState({lens:k}),"sort");
    b.title=helpOf(k);b.setAttribute("aria-pressed",k===order);b.dataset.control="reliability-"+k;
  });
  rows.sort((a,b)=>finite(a[order])&&finite(b[order])?(a[order]-b[order])*(lower(order)?1:-1):Number(finite(b[order]))-Number(finite(a[order])));
  exportRows(head,rows,"robustness");
  const maximum=Object.fromEntries(axes.map(k=>[k,Math.max(.0001,...rows.map(r=>Math.abs(r[k]||0)))]));
  table(card,["Model",...hdr],rows,r=>[modelButton(r.id),...axes.map(k=>cell=>{
    const v=r[k];if(!finite(v)){cell.textContent="—";return;}
    const b=button(cell,showVal(v,k),()=>setState({detail:"measure",measure:k,focus:r.id,sort:""}),"meter");
    b.title=label(r.id)+" · "+helpOf(k);
    b.style.setProperty("--fraction",100*Math.abs(v)/(lower(k)?maximum[k]:1)+"%");
    if(lower(k))b.classList.add("change");
  })],"matrix");
  html("p","Select a cell for the individual test. Teal shows the share of informative reversals followed. Orange shows probability movement beyond replay. Each column has its own scale. A dash indicates incomplete coverage.",card,"fine");
  return card;
}

// Contrast answer distances with encoder distances and an explicit chance reference.
function geometryView(box,dataset){
  if(!geometry.length)return;
  const card=node(box,"card relation");
  const head=heading(card,"A3   /   Two ways to compare texts","Do similar texts get similar answers?",
    "An encoder represents what the text says. A decision model assigns probabilities to a specific question. We compare which texts each representation puts close together.");
  const controls=node(card,"controls"),encoders=geometry.map(p=>p.arm);
  const a=loadLabel("encoder",encoders);
  const c=loadLabel("focus",baseOrder);
  choose(controls,"anchor-encoder","Reference encoder",entries(encoders,id=>embeddingName(id.split("/")[1])),a,encoder=>setState({encoder}));
  choose(controls,"anchor-model","Decision model",entries(baseOrder,label),c,focus=>setState({focus}));
  const ids=dataset?[dataset]:catalogue.map(d=>d.id);
  const series=(id,k,role)=>{
    const entries=role==="embedder"?
      D.controls.filter(r=>r.evaluation==="A3"&&r.arm.startsWith("geometry/")&&r.metric===k&&
        ((r.component===id&&r.arm===a)||(r.component===a.split("/")[1]&&r.arm==="geometry/"+id))):
      cellsOf(panels.find(p=>p.arm===a&&p.metric===k&&p.evaluation==="A3")||{cells:[]},id);
    const map=new Map(entries.map(r=>[r.dataset,r.value]));
    if(map.size!==entries.length)return null;
    return mean(ids.map(d=>map.get(d)));
  };
  const enc=encoders.filter(n=>n!==a).map(n=>n.split("/")[1]);
  const measurements=[];
  const charts=node(card,"dual");
  for(const [metric,baseline,caption,detail] of [
    ["spearman","null_mean","All text pairs","How similarly do the two representations order pairs from nearest to farthest? Spearman ρ can range from −1 to 1."],
    ["neighbour_overlap","chance_overlap","Closest neighbours","For each text we compare up to ten nearest neighbours. What share of them appear in both lists?"]]){
    const panel=node(charts,"relation-panel");
    html("b",caption,panel);
    html("p",detail,panel);
    const values=[["Chance",series(c,baseline),"neutral"],[label(c),series(c,metric),"one"],
      ...enc.map(id=>[embeddingName(id),series(id,metric,"embedder"),"two"])];
    const low=Math.min(0,...values.map(r=>r[1]).filter(finite));
    const max=Math.max(.01,...values.map(r=>r[1]).filter(finite));
    for(const [name,v,kind] of values){
      const row=node(panel,"relation-row "+kind);
      html("span",name,row);
      const rail=node(row,"relation-line");
      if(finite(v)){
        const bar=node(rail);
        bar.style.left=(Math.min(0,v)-low)/(max-low)*100+"%";
        bar.style.width=Math.abs(v)/(max-low)*100+"%";
      }
      html("b",metric==="spearman"?ordinary(v):pct(v),row);
      measurements.push({dataset:dataset||"all",reference:a,metric,comparison:name,value:v});
    }
  }
  exportRows(head,measurements,"text-relationships");
  html("p","The blue bar compares the selected decision model with the reference encoder. Green compares another encoder with that reference. Grey shows chance agreement. Higher agreement does not imply better predictions.",card,"fine");
}

// Compare only scores defined on the same set of tasks. Calibration is classification-only.
function pairedBehaviour(cells,ids,x,y){
  const axes=[x,y].map(key=>cells.filter(r=>r.measure===key&&ids.includes(r.component)&&finite(r.value)));
  const tasks=[...new Set(axes[0].map(r=>r.dataset))].filter(d=>axes[1].some(r=>r.dataset===d));
  if(!tasks.length)return [];
  return ids.map(id=>{
    const [a,b]=axes.map(rows=>{
      const values=rows.filter(r=>r.component===id&&tasks.includes(r.dataset));
      if(values.length!==tasks.length||new Set(values.map(r=>r.dataset)).size!==tasks.length)return null;
      return mean(values.map(r=>r.value));
    });
    return {id,x:a,y:b,tasks:tasks.length};
  }).filter(r=>finite(r.x)&&finite(r.y));
}
function behaviourLink(card,y){
  const x=y==="calibration"?"multiclass_auc":y==="regression_rho"?"stability":"calibration";
  const values=pairedBehaviour(D.site_per_dataset,baseOrder,x,y);
  if(values.length<3)return;
  const ids=values.map(r=>r.id),id=loadLabel("focus",ids);
  const lens=node(card,"quality-lens");
  const caption=node(lens,"lens-copy");
  html("h3",x==="stability"?"Do stable models order outcomes better?":"Does discrimination go with calibration?",caption);
  html("p","Both axes use the same "+count(values[0].tasks,"dataset")+". "+
    (x==="stability"?"Upper left combines better ordering with less movement after rewording.":
     y==="calibration"?"Lower right combines higher AUC with lower calibration error.":"Upper left combines higher AUC with lower calibration error."),caption);
  const tools=node(caption,"controls");
  choose(tools,"quality-model","Highlight",entries(ids,label),id,focus=>setState({focus}));
  const r=values.find(z=>z.id===id);
  for(const [k,v] of [[x,r.x],[y,r.y]]){
    const row=node(caption,"chosen-stat");
    html("span",titleOf(k),row);html("b",showVal(v,k),row);
  }
  exportRows(caption,values.map(r=>({component:r.id,[x]:r.x,[y]:r.y,datasets:r.tasks})),"matched-behaviour");
  scatter(node(lens),values,x,y,id,null,focus=>setState({focus}));
}
