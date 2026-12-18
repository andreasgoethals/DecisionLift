function complementSummary(){
  const data=D.complements||[];
  if(!data.length)return;
  const labels={B1:"Structured + text flags",B2:"Structured + generic E5",B3:"Structured + fine-tuned E5"};
  const card=node(root,"card beyond"),scope=loadLabel("subset",["all","classification","regression"]);
  const rows=data.filter(r=>scope==="all"||(scope==="regression")===(r.metric==="r2"));
  const head=heading(card,"Across the benchmark","Do decision features help when the predictor already uses text?",
    "We add decision features to each baseline. Each comparison uses the median score across "+
    data[0].models+" fixed models on one dataset with one predictor. Means keep AUC and R² separate.");
  exportRows(head,rows,"complements");
  segment(card,"Task family",[["all","All tasks"],["classification","Classification"],["regression","Regression"]],scope,
    subset=>setState({subset}));
  const legend=node(card,"legend");
  for(const [cls,t] of [["up","Higher"],["same","Within ±0.001"],["down","Lower"]])html("span",t,legend,cls);
  for(const k of distinct(rows.map(r=>r.evaluation))){
    const part=rows.filter(r=>r.evaluation===k);
    const plus=part.filter(r=>r.change>.001).length,minus=part.filter(r=>r.change<-.001).length;
    const counts=[plus,part.length-plus-minus,minus];
    const row=node(card,"gainSplit");
    html("b",labels[k],row);
    const bar=node(row,"splitBar");bar.setAttribute("aria-hidden","true");
    ["up","same","down"].forEach((cls,i)=>{node(bar,cls).style.width=100*counts[i]/part.length+"%";});
    const text=html("span",plus+" higher · "+counts[1]+" tied · "+minus+" lower",row);
    const means=node(row,"gainMeans");
    for(const [family,unit] of [["classification","AUC"],["regression","R²"]]){
      const matches=part.filter(p=>(p.metric==="r2")===(family==="regression"));
      if(matches.length)html("span",delta(mean(matches.map(r=>r.change)),4)+" "+unit,means);
    }
  }
  html("small","We count a gain above 0.001 as higher and a loss larger than 0.001 as lower. The same models and tasks recur across comparisons, so these counts are descriptive. E5 encodes the text either directly or after adaptation to training labels.",card);
}
function findings(){
  const hasGain=scoreKeys.includes("utility");
  const yKey=hasGain?"utility":scoreKeys.find(k=>!["cost","a3_similarity"].includes(k));
  const options=scoreKeys.filter(k=>k!==yKey);
  const xKey=loadLabel("x",options,options.includes("cost")?"cost":options[0]);
  const full=baseOrder.map(id=>({id,x:val(id,xKey),y:val(id,yKey)}));
  const matched=full.filter(r=>finite(r.x)&&finite(r.y)).map(r=>r.id);
  const active=loadLabel("focus",matched),peer=loadLabel("peer",matched.filter(c=>c!==active));
  if(matched.length&&(state.focus!==active||state.peer!==peer)){
    Object.assign(state,{focus:active,peer});
    try{history.replaceState(null,"",address());}catch{}
  }
  const lead=scoreByModel.get(baseOrder[0]);
  const header=banner("DecisionLift    /    A benchmark for tables with text","What can a question add to a table?",
    "A question tells a decision model what to look for in text without training on task labels. We study how it answers and what those answers add to a tabular predictor, even after its text encoder has been fine-tuned.");
  scopeLinks(header);
  if(!models.length){html("p","This release contains no measured decision models.",root,"note");return;}
  if(!yKey||!matched.length){answers();return;}
  pairedOverview(active,peer);
  complementSummary();
  rankAgreementPanel();
  const section=node(root,"section-break");
  section.tabIndex=-1;
  button(header.querySelector(".mast-copy"),options.includes("cost")?"Model ranking and cost ↓":"Model ranking ↓",()=>{
    if(options.includes("cost")&&xKey!=="cost")setState({x:"cost",sort:""});
    const target=root.querySelector(".section-break");
    target.focus({preventScroll:true});
    target.scrollIntoView();
  },"jump-ranking");
  html("h2","Which models are worth the compute?",section);
  html("p","Lift measures the share of the gap to a perfect score that decision features close. Moving from 0.80 to 0.85 closes 25% of that gap.",section);
  const grid=node(root,"split");
  const story=node(grid,"card analysis");
  const head=heading(story,"Compare models",xKey==="cost"&&hasGain?"Do costlier models add more?":
    "How does "+titleOf(xKey).toLowerCase()+" relate to "+titleOf(yKey).toLowerCase()+"?");
  const selectRow=node(story,"controls xcontrol");
  const rename=k=>k==="cost"?"Extraction time":titleOf(k);
  choose(selectRow,"x-measure","Horizontal axis",entries(options,rename),xKey,x=>setState({x}));
  const n=axisRow(active,xKey)?.expected_datasets;
  const need=hasGain?count(lead?.eligible_datasets??lead?.datasets??0,"dataset"):"";
  html("span",n?count(n,"dataset")+" for "+titleOf(xKey).toLowerCase()+(hasGain?" · "+need+" for lift":""):
    (xKey==="cost"?hardware.map(h=>h.toUpperCase()).join(", ")+" · extraction only":"Compare model averages"),selectRow,"muted");
  if(!hasGain)html("p",helpOf(yKey),head);
  const pick=id=>setState({focus:id,peer:id===peer?active:peer});
  if(matched.length<full.length)html("p",count(full.length-matched.length,"model")+
    " lack complete measurements for "+titleOf(xKey).toLowerCase()+". Only complete pairs can be selected. The leaderboard keeps all ranked models.",story,"fine");
  scatter(story,full,xKey,yKey,active,peer,pick);
  inspect(story,active,peer,xKey,yKey);
  const board=node(grid,"card ranks");
  heading(board,"Leaderboard",hasGain?"How much does each model add?":titleOf(yKey));
  if(hasGain){
    html("div",need+" out of "+catalogue.length+" · "+count(preds.length,"predictor")+" · "+conf(yKey)+" intervals",board,"fine");
  }else html("p",helpOf(yKey),board);
  const sortByX=state.sort==="x";
  const sorted=full.filter(p=>finite(p.y)).sort((a,b)=>{
    const x=sortByX?a.x:a.y,y=sortByX?b.x:b.y;
    if(!finite(x)||!finite(y))return Number(finite(y))-Number(finite(x));
    return (x-y)*(lower(sortByX?xKey:yKey)?1:-1);
  });
  const rank=rankOf(full,"y",lower(yKey));
  const interval=id=>{
    const row=hasGain?scoreByModel.get(id):axisRow(id,yKey);
    return [row?.ci_low,row?.ci_high];
  };
  const [lo,hi]=extent(sorted.flatMap(r=>[r.y,...interval(r.id)]).filter(finite));
  const labels=node(board,"rankrow titles");
  html("span","#",labels);html("span","Decision model",labels);
  const hdr=(k,t)=>button(labels,t+(state.sort===k||(!sortByX&&k==="y")?" ▾":""),()=>setState({sort:k}),"sort");
  hdr("y",hasGain?"Lift":titleOf(yKey));html("span","Interval",labels);hdr("x",xKey==="cost"?"GPU s/1k":titleOf(xKey));
  for(const r of sorted){
    const b=button(board,undefined,()=>pick(r.id),"rankrow"+(r.id===peer?" second":""));
    b.disabled=!finite(r.x);b.setAttribute("aria-pressed",r.id===active);b.dataset.control="pick-"+r.id;
    html("span",rank.get(r.id),b);html("span",label(r.id),b);
    html("strong",showVal(r.y,yKey),b);
    const ci=interval(r.id);strip(b,r.y,lo,hi,ci);
    html("span",showVal(r.x,xKey),b);
    b.title=fullLabel(r.id)+(ci.every(finite)?" · "+conf(yKey)+" interval "+ci.map(v=>showVal(v,yKey)).join(" to "):"");
  }
  html("small","Choose a row with both measurements. Ranks use unrounded scores. The vertical tick marks zero when it falls within the interval scale.",board);
  const links=node(board,"links");
  button(links,"Inspect "+label(active)+" →",()=>openProfile(active),"link");
  exportRows(links,sorted.map(r=>({model:label(r.id),rank:rank.get(r.id),[yKey]:r.y,ci_low:interval(r.id)[0],ci_high:interval(r.id)[1],[xKey]:r.x})),"findings");
  const go=node(root,"jump");
  for(const [tag,title,text,id] of [
    ["A","Model behaviour","Explore what the answers reveal, what changes them and how they group similar texts.","behaviour"],
    ["B","Prediction gains","Check raw scores and compare different ways to represent the text.","gains"],
    ["↗","Datasets","Inspect targets, text fields and the source of each task.","datasets"]]){
    const phase=Object.keys(groups).find(g=>groups[g].keys.includes(xKey));
    const b=button(go,undefined,()=>goTo(id,id==="behaviour"&&phase?{focus:active,phase,measure:xKey}:{focus:active}));html("i",tag,b);html("b",title+" →",b);html("span",text,b);
  }
}
