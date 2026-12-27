// The same exploratory contrast as the framework notebook. No rank or eligibility changes.
function rankAgreementPanel(){
  const data=D.within_task_links||[];
  if(!data.length)return;
  const card=node(root,"card association-card");
  const head=heading(card,"Linking A and B   /   Exploratory","Which answer patterns track larger gains?",
    "Within each dataset and predictor, we rank "+data[0].models+" models by each behaviour and by the gain from their features. Higher ranks on raw error or sensitivity mean more error or movement.");
  const filter=node(card,"controls");
  const choices=distinct(data.map(r=>r.predictor));
  const predictor=loadLabel("linkpred",choices,"all");
  choose(filter,"link-predictor","Predictor",[["all","All predictors"],...entries(choices,learner)],predictor,linkpred=>setState({linkpred}));
  const families=[["all","All tasks"],["classification","Classification"],["regression","Regression"]];
  const kind=loadLabel("linkfamily",families.map(([id])=>id));
  const eligible=data.filter(r=>kind==="all"||((kind==="regression")===(meta.get(r.dataset)?.task==="regression")));
  if(data.every(r=>meta.get(r.dataset)?.task)){
    segment(filter,"Correlation tasks",families,kind,linkfamily=>setState({linkfamily,linkdata:""}));
  }
  const tasks=distinct(eligible.map(r=>r.dataset));
  const dataset=loadLabel("linkdata",tasks,"all");
  choose(filter,"link-dataset","Dataset",[["all","All datasets"],...entries(tasks,dataName)],dataset,linkdata=>setState({linkdata}));
  const subset=eligible.filter(p=>(predictor==="all"||p.predictor===predictor)&&(dataset==="all"||p.dataset===dataset));
  if(!subset.length){html("p","No complete rankings for this selection.",card,"note");return;}
  exportRows(head,subset,"within-task-correlations");
  const rows=node(card,"association-grid");
  const grid=node(rows,"link-table");
  const hdr=node(grid,"link-band band-head");
  for(const name of ["Measure · datasets","B1 · Structured","B2 · Generic E5","B3 · Fine-tuned E5"])html("span",name,hdr);
  let group;
  for(const axis of [...groups.A1.keys,...groups.A2.keys]){
    const ms=subset.filter(p=>p.axis===axis);
    if(!ms.length)continue;
    const label=groups.A1.keys.includes(axis)?"Requires known outcomes":"Can be measured without outcomes";
    if(group!==label){html("div",label,grid,"link-label");group=label;}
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
    html("h3","Which signals need labels?",read);
    html("p","With fine-tuned embeddings, the correlations for separating or ordering outcomes range from "+delta(Math.min(...matched),2)+" to "+delta(Math.max(...matched),2)+". Those checks need labels. Rewording sensitivity can be measured without labels, but its correlation here is only "+delta(shift,2)+".",read);
  }else html("h3","How to read the ranks",read);
  if(dataset==="all"&&kind==="all"){
    const byFamily=[false,true].map(isReg=>{
      const part=sensitivity.filter(r=>meta.get(r.dataset)?.task&&(meta.get(r.dataset).task==="regression")===isReg);
      return mean(distinct(part.map(r=>r.dataset)).map(d=>mean(part.filter(r=>r.dataset===d).map(r=>r.B3))));
    });
    if(byFamily.every(finite)&&byFamily[0]*byFamily[1]<0){
      html("p","For rewording and B3, the average hides opposite signs. Classification gives "+delta(byFamily[0],2)+
        " and regression "+delta(byFamily[1],2)+". Use the task filter to compare.",read,"family-note");
    }
  }
  html("p","Positive values pair higher measurements with larger gains. For AUC, higher means better discrimination.",read,"positive-link");
  html("p","Negative values pair lower measurements with larger gains. This can favour lower calibration error or sensitivity.",read,"negative-link");
  html("p","Near zero means little average agreement. Choose a row to inspect the measure in Group A.",read);
  html("small","Each cell is mean Spearman ρ. We average over predictors first, then over datasets with complete scores for that measure. Dataset counts vary by row. These associations do not validate a rule for choosing models in advance.",card);
}

// The diagram is decorative. All quantity and colour encodings live in the charts below.
// A schematic of the request and predictor, independent of the measured scores.
function mechanism(box){
  const graph=el("svg",{viewBox:"0 0 442 153",class:"mechanism",role:"img",
    "aria-label":"The decision model reads row text and a fixed question. Answer probabilities join structured features at the tabular predictor, which makes the prediction."},box);
  function shape(x,y,w,h,cls,r=6){
    return el("rect",{x,y,width:w,height:h,rx:r,class:cls},graph);
  }
  function textAt(x,y,text,cls="flow-label"){
    el("text",{x,y,"text-anchor":"middle",class:cls},graph,text);
  }
  function arrow(d,tip,second=false){
    el("path",{d,fill:"none",class:"flow-line"+(second?" base":"")},graph);
    el("path",{d:tip,class:"flow-tip"+(second?" base":"")},graph);
    el("path",{d,fill:"none",class:"flow-dot"+(second?" base":"")},graph);
  }
  for(const [x,y,w] of [[4,6,118],[4,43,118],[4,108,118]])shape(x,y,w,30,"flow-box",8);
  textAt(63,26,"Row text");textAt(63,63,"Fixed question");
  textAt(63,128,"Table inputs");
  arrow("M122 21 H129 Q137 21 137 30 V44 H153","M151 40 l7 4 -7 4z");
  arrow("M122 58 H129 Q137 58 137 50 V44 H153","M151 40 l7 4 -7 4z");
  shape(159,5,121,94,"flow-model",11);
  textAt(219,25,"Decision model","flow-title");
  for(const [i,w] of [29,48,12].entries()){
    shape(175,36+13*i,89,7,"flow-track",3);
    shape(175,36+13*i,w,7,"flow-bar",3);
  }
  textAt(219,88,"Probabilities","flow-label");
  arrow("M280 52 H315","M313 48 l7 4 -7 4z");
  arrow("M122 123 H287 Q300 123 300 110 V86 Q300 79 307 79 H315","M313 75 l7 4 -7 4z",true);
  shape(321,32,115,65,"flow-predictor",12);
  textAt(378,60,"Tabular","flow-title");textAt(378,77,"predictor","flow-title");
  arrow("M378 97 V117","M374 114 l4 7 4 -7z");
  textAt(378,137,"Prediction","flow-title");
}
function banner(tag,title,message){
  const outer=node(root,"mast "+page);
  const copy=node(outer,"mast-copy");
  html("div",tag,copy,"kicker");
  html("h1",title,copy);
  html("p",message,copy);
  if(page==="findings")mechanism(outer);
  return outer;
}
function scopeLinks(box){
  const scope=node(box.querySelector(".mast-copy"),"scope");
  for(const [n,word,dest,opts] of [[models.length,"Decision models","ranking",{}],[catalogue.length,"Datasets","datasets",{}],
                                  [preds.length,"Predictors","gains",{mode:"matrix"}]]){
    if(!n)continue;
    const b=button(scope,undefined,()=>goTo(dest,opts));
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
