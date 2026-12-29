// Pairing by training draw is done in the summary builder. Hold the entire dataset and predictor
// panel fixed across sizes. The three lines are alternative additions to the same structured inputs.
function budgetSeries(rows,tasks,predictors,roster,sizes,model,encoder,stat,useDrawMedian=false){
  if(!tasks.length||!sizes.length||!predictors.length||(!model&&!roster.length))return [];
  const key=(id,predictor,size)=>JSON.stringify([id,predictor,size]);
  const cells=new Map();
  for(const row of rows){
    const k=key(row.dataset,row.predictor,row.training_size);
    if(!cells.has(k))cells.set(k,new Map());
    const cell=cells.get(k),id=row.arm+"/"+row.component;
    cell.set(id,cell.has(id)?null:row);
  }
  const combine=stat==="mean"?mean:median;
  const points=[];
  for(const size of sizes){
    const panel=[];
    let draws=null;
    for(const dataset of tasks)for(const predictor of predictors){
      const cell=cells.get(key(dataset,predictor,size));
      if(!cell)return [];
      const decisions=(model?[model]:roster).map(m=>cell.get("non_text_plus_both/"+m));
      const frozen=cell.get("non_text_plus_frozen_e5/"+encoder);
      const probe=cell.get("non_text_plus_supervised_probe/e5_small_v2");
      const mid=!model&&useDrawMedian?cell.get("median_per_draw/reference"):null;
      const bundle=[...decisions,frozen,probe];
      if(!model&&useDrawMedian)bundle.push(mid);
      if(!bundle.every(r=>finite(r?.gain)&&finite(r.baseline)&&r.draws>0))return [];
      draws??=probe.draws;
      if(!bundle.every(r=>r.draws===draws&&r.metric===probe.metric&&r.baseline===probe.baseline))return [];
      panel.push({dataset,predictor,answers:mid?mid.gain:median(decisions.map(r=>r.gain)),frozen:frozen.gain,probe:probe.gain});
    }
    const keys=["answers","frozen","probe"];
    const summary=Object.fromEntries(keys.map(k=>[k,combine(panel.map(r=>r[k]))]));
    summary.vs_probe=combine(panel.map(r=>r.answers-r.probe));
    summary.vs_frozen=combine(panel.map(r=>r.answers-r.frozen));
    const low=panel.flatMap(r=>keys.map(method=>({method,dataset:r.dataset,predictor:r.predictor,value:r[method]})))
      .reduce((a,b)=>a.value<b.value?a:b);
    points.push({size,draws,pairs:panel.length,...summary,low});
  }
  return points;
}
function budgetChoices(data){
  const curves=D.budget_curves||{};
  const all=distinct(data.map(r=>r.dataset));
  if(curves.main){
    return ["main","extended"].filter(k=>curves[k]?.sizes?.length).map(k=>({
      key:k,sizes:curves[k].sizes,ids:curves[k].datasets==="all_selected"?catalogue.map(d=>d.id):curves[k].datasets
    }));
  }
  const sizes=distinct(data.map(r=>r.training_size)).sort((a,b)=>a-b);
  const known=new Map(sizes.map(n=>[n,new Set(data.filter(r=>r.training_size===n).map(r=>r.dataset))]));
  const common=sizes.filter(n=>known.get(n).size===all.length);
  const choices=common.length?[{key:"main",ids:all,sizes:common}]:[];
  const both=all.filter(id=>sizes.every(n=>known.get(n).has(id)));
  if(both.length&&both.length!==all.length)choices.push({key:"extended",ids:both,sizes});
  return choices;
}
function budgetValue(v){
  return Math.abs(v)>=1000?v.toExponential(2):delta(v,4);
}
function budgetPlot(box,points,legend,unit,stat){
  const worst=points.reduce((a,b)=>a.low.value<b.low.value?a:b);
  const wrap=node(box,"budget-plot"),width=Math.max(233,Math.floor(wrap.getBoundingClientRect().width));
  const compact=width<405;
  const values=points.flatMap(r=>legend.map(([k])=>r[k]));
  const [lo,hi]=extent([0,...values],.06),huge=Math.max(Math.abs(lo),Math.abs(hi))>=1000;
  const left=huge?63:44,right=width-(compact?20:25),top=12,bottom=compact?147:174;
  const x=scale(0,points.length-1||1,left,right),y=scale(lo,hi,bottom,top);
  const svg=el("svg",{width:"100%",viewBox:[0,0,width,bottom+36].join(" "),role:"group",
    "aria-label":"Change in "+unit+" by training size"},wrap);
  for(const t of ticks(lo,hi,4)){
    el("line",{x1:left,x2:right,y1:y(t),y2:y(t),class:t===0?"axis":"grid"},svg);
    el("text",{x:left-7,y:y(t)+4,"text-anchor":"end"},svg,Math.abs(t)>=1000?t.toExponential(1):String(t));
  }
  const inspect=node(box,"budget-read");
  const cap=html("b",undefined,inspect);
  const read=legend.map(([key,title])=>{
    const row=node(inspect,"series-"+key);
    html("span",title,row);
    const v=html("strong",undefined,row);
    return p=>{v.textContent=budgetValue(p[key]);};
  });
  const targets=[];
  function show(i){
    const p=points[i];
    cap.textContent=integer(p.size)+" training rows · "+count(p.draws,"draw")+" per fold";
    for(const update of read)update(p);
    for(const [j,g] of targets.entries())g.setAttribute("aria-pressed",j===i);
  }
  for(const [k] of legend){
    const line=el("g",{class:"series-"+k},svg);
    el("path",{d:points.map((r,i)=>(i?"L":"M")+x(i)+" "+y(r[k])).join(" "),stroke:"currentColor",
      "stroke-width":2.5,"stroke-dasharray":k==="probe"?"6 3":"none",fill:"none"},line);
    for(const [i,r] of points.entries()){
      const a=x(i),b=y(r[k]);
      if(k==="answers")el("circle",{cx:a,cy:b,r:4.7,fill:"currentColor",stroke:"var(--paper)","stroke-width":1.4},line);
      else el("rect",{x:a-3,y:b-3,width:6,height:6,fill:"currentColor",stroke:"var(--paper)",
        "stroke-width":.9,transform:"rotate("+(k==="probe"?45:0)+" "+a+" "+b+")"},line);
    }
  }
  for(const [i,p] of points.entries()){
    const step=(right-left)/(points.length-1||1);
    const text=integer(p.size)+" training rows · "+legend.map(([k,t])=>t+" "+budgetValue(p[k])).join(" · ");
    const g=el("g",{tabindex:"0",role:"button","aria-label":text,class:"size-slice"},svg);
    targets.push(g);
    if(!compact||points.length<6||!i||i%2===1||i===points.length-1)
      el("text",{x:x(i),y:bottom+21,"text-anchor":"middle"},g,integer(p.size));
    el("line",{x1:x(i),x2:x(i),y1:top,y2:bottom,class:"probe-line"},g);
    el("rect",{x:x(i)-step/2,y:top,width:step,height:bottom+25,fill:"transparent"},g);
    // Scrolling a focused chart under a stationary pointer must preserve the keyboard choice.
    g.setAttribute("data-control","training-"+unit+"-"+p.size);
    g.onfocus=()=>show(i);
    g.onclick=()=>setState({training:String(p.size)});
    g.onpointermove=e=>{if(e.pointerType==='mouse'&&(e.movementX||e.movementY))show(i);};
    g.onkeydown=e=>{if(["Enter"," "].includes(e.key)){e.preventDefault();g.onclick();}};
  }
  show(Math.max(0,points.findIndex(p=>String(p.size)===state.training)));
  if(points.length>1){
    const first=points[0],last=points.at(-1);
    const gaps=node(box,"budget-differences");
    html("b","Paired "+stat+" difference · "+unit,gaps);
    for(const text of [integer(first.size)+" rows",integer(last.size)+" rows"])html("b",text,gaps);
    for(const [key,name] of [["vs_frozen","Answers − frozen"],["vs_probe","Answers − probe"]]){
      html("span",name,gaps);
      for(const row of [first,last])html("strong",budgetValue(row[key]),gaps,row[key]<0?"loss":"gain");
    }
  }
  if(points.length>=3){
    const peak=points.reduce((best,p)=>p.vs_frozen>best.vs_frozen?p:best);
    if(peak.vs_frozen>0){
      const first=points[0],last=points.at(-1),encoder=legend.find(([k])=>k==="frozen")[1];
      const trend=peak===first&&last.vs_frozen>=0&&points.every((p,i)=>!i||p.vs_frozen<points[i-1].vs_frozen);
      const note=trend?"The difference from "+encoder+" shrinks at every larger training size.":
        "The largest observed gain over "+encoder+" is "+budgetValue(peak.vs_frozen)+" "+unit+
        " at "+integer(peak.size)+" rows.";
      if(peak.vs_frozen-last.vs_frozen>.001||peak.vs_frozen-first.vs_frozen>.001)html("p",note,box,"fine");
    }
  }
  if(worst.low.value< -1){
    const r=worst.low;
    const note=node(box,"budget-warning");
    html("b","Extreme loss at "+integer(worst.size)+" rows",note);
    html("span",learner(r.predictor)+" · "+dataName(r.dataset)+" · "+legend.find(([k])=>k===r.method)[1]+" ("+
      budgetValue(r.value)+" "+unit+"). The mean is sensitive to extreme values. This observation is included in the plotted summary.",note);
  }
}
function budgetPanel(box,short=false){
  const data=D.label_budget||[],curves=budgetChoices(data);
  if(!curves.length){html("p","No matched training sizes for these tasks.",box,"note");return;}
  const choices=curves.map(c=>[c.key,integer(c.sizes[0])+"–"+integer(c.sizes.at(-1))+" · "+count(c.ids.length,"dataset")]);
  const curve=short?curves[0]:curves.find(c=>c.key===state.curve)||curves[0];
  const options=distinct(data.filter(r=>r.arm==="non_text_plus_both").map(r=>r.component));
  const roster=referenceRoster.length?fixedModels:options;
  const predictors=distinct(data.map(r=>r.predictor));
  const withdrawn=D.budget_version===1 && predictors.includes("linear") &&
    data.some(r=>meta.get(r.dataset)?.task==="regression") &&
    !data.some(r=>r.predictor==="linear" && meta.get(r.dataset)?.task==="regression");
  const common=(preds.length?preds:predictors).filter(p=>!withdrawn||p!=="linear");
  const encoders=distinct(data.filter(r=>r.arm==="non_text_plus_frozen_e5").map(r=>r.component));
  if(!roster.length){
    html("p","The reference models or their recorded versions are incomplete. A median would compare different panels.",box,"note");
    if(short){
      if(options.length)button(box,"Inspect individual models →",()=>goTo("gains",{mode:"budget",budgetmodel:options[0]}),"link");
      return;
    }
    if(!options.length)return;
  }
  const model=short?"":loadLabel("budgetmodel",options,roster.length?"":options[0]);
  const predictor=short?"":loadLabel("budgetpredictor",predictors,"");
  const dataset=short?"":loadLabel("budgetdata",curve.ids,"");
  const encoder=short?"e5_small_v2":loadLabel("budgetencoder",encoders,encoders.includes("e5_small_v2")?"e5_small_v2":encoders[0]);
  const stat=loadLabel("stat",["mean","median"]);
  const title=heading(box,"B5   /   Labelled training rows","Do decision features help more when labels are scarce?",
    "Start with the same structured inputs at each training size. Add one of three text representations and measure the change on fixed test rows. The supervised probe learns from the available labels using frozen E5-small embeddings.");
  if(D.budget_version===1)html("p",withdrawn?
    "B5 starts at 128 labels. We withdrew the original linear regression fits because of numerical instability. The common panel uses CatBoost, Causilo and TabPFN. Select Linear/logistic to inspect classification alone.":
    "Original B5 · Starts at 128 labels. Check individual predictors before interpreting the mean.",box,"fine");
  if(D.budget_version===2)html("p","Revised B5 · Ten draws at 32 and 64 labels per split. All linear regression comparisons use the same regularisation.",box,"fine");
  if(D.budget_version===3)html("p","Ten draws per split at 32 and 64 labels. In this experiment, ridge regression bounds each input by its range in the training sample.",box,"fine");
  const filter=node(box,"controls budget-filter");
  if(!short){
    if(choices.length>1)choose(filter,"budget-curve","Dataset group",choices,curve.key,curve=>setState({curve,budgetdata:""}));
    choose(filter,"budget-data","Dataset",[["","All in this group"],...entries(curve.ids,dataName)],dataset,budgetdata=>setState({budgetdata}));
    choose(filter,"budget-predictor","Predictor",[["",withdrawn?"Common panel (3)":"Benchmark predictors"],...entries(predictors,learner)],predictor,budgetpredictor=>setState({budgetpredictor}));
    const median=roster.length?[["","Median of "+count(roster.length,"model")]]:[];
    choose(filter,"budget-model","Decision features",[...median,...entries(options,label)],model,budgetmodel=>setState({budgetmodel}));
    choose(filter,"budget-encoder","Frozen embeddings",entries(encoders,embeddingName),encoder,budgetencoder=>setState({budgetencoder}));
  }
  segment(filter,"Summary across dataset–predictor pairs",[["mean","Mean across pairs"],["median","Median across pairs"]],stat,stat=>setState({stat}));
  html("span","Across dataset–predictor pairs · choose a point to read the values",filter,"muted");
  const legend=[["answers",model?label(model):"Decision features"],["frozen","Frozen "+embeddingName(encoder)],["probe","Supervised probe"]];
  const panel=node(box,"budget-panels");
  const exports=[],plots=[];
  for(const reg of [false,true]){
    const tasks=curve.ids.filter(id=>(!dataset||dataset===id)&&meta.has(id)&&(meta.get(id).task==="regression")===reg);
    if(!tasks.length)continue;
    const selected=predictor?[predictor]:common;
    const points=budgetSeries(data,tasks,selected,roster,curve.sizes,model,encoder,stat,referenceRoster.length>0);
    const unit=reg?"R²":"AUC",pane=node(panel,"budget-pane");
    const cap=node(pane,"gain-cap");
    html("b",reg?"Regression · Δ R²":"Classification · Δ AUC",cap);
    html("span",count(tasks.length,"dataset"),cap);
    if(!points.length){
      html("p",withdrawn&&reg&&predictor==="linear"?"The original linear regression series has been withdrawn.":
        "Incomplete coverage for this comparison. Change the dataset, predictor or model.",pane,"note");continue;
    }
    plots.push({pane,points,unit});
    for(const {low,...r} of points)exports.push({...r,curve:curve.key,dataset:dataset||"all",datasets:tasks.length,
      predictor:predictor||selected.join("+"),decision_model:model||(referenceRoster.length?"median within draw":"median after averaging draws"),encoder,metric:unit,statistic:stat});
  }
  // Finalise the grid before measuring either SVG, including the single-dataset layout.
  for(const {pane,points,unit} of plots)budgetPlot(pane,points,legend,unit,stat);
  exportRows(title,exports,"training-size");
  html("p","The horizontal axis doubles the number of labelled rows per training fold. We pair each draw before averaging the changes. Select a training size to compare both panels at that size."+
    (model?"":referenceRoster.length?" On each draw we take the median gain across "+count(roster.length,"decision model")+" before averaging draws.":
      " The decision curve takes a median across models after averaging draws.")+
    " Each panel keeps the same datasets at every size. Paired differences subtract the alternative within each dataset and predictor first. The study also shows curves with random-effects pooling.",box,"fine");
  if(short)button(box,"Select a model, predictor or training range →",()=>goTo("gains",{mode:"budget",stat,training:state.training}),"link");
}
