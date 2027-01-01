function ranking(){
  const hasGain=scoreKeys.includes("utility");
  const targets=["utility",...tuningKeys];
  const yKey=hasGain?loadLabel("mode",targets):scoreKeys.find(k=>!["cost","a3_similarity"].includes(k));
  const tuned=extraScores[yKey];
  const options=scoreKeys.filter(k=>k!==yKey);
  const xKey=loadLabel("x",options,options.includes("cost")?"cost":options[0]);
  const full=baseOrder.map(id=>({id,x:val(id,xKey),y:val(id,yKey)})).filter(r=>finite(r.y));
  const matched=full.filter(r=>finite(r.x)&&finite(r.y)).map(r=>r.id);
  const active=loadLabel("focus",matched),peer=loadLabel("peer",matched.filter(c=>c!==active));
  if(matched.length&&(state.focus!==active||state.peer!==peer)){
    Object.assign(state,{focus:active,peer});
    try{history.replaceState(null,"",address());}catch{}
  }
  const lead=scoreByModel.get(baseOrder[0]);
  banner("Leaderboard",tuned?"Which features improve on fine-tuned text?":"Which models supply the most useful features?",
    tuned?tuned[1]+" This secondary comparison includes all tasks in the selected family, with equal weight per dataset and predictor.":
    "The primary rank measures the share of the gap to a perfect score that decision features close beyond structured inputs and text availability. Moving from 0.80 to 0.85 closes 25% of that gap.");
  if(!models.length){html("p","This release contains no measured decision models.",root,"note");return;}
  if(!tuned){
    const unranked=D.leaderboard.filter(r=>models.includes(r.component)&&utilityStatus(r));
    if(unranked.length){
      const box=more(root,"Unranked measurements · "+count(unranked.length,"model"));
      table(box,["Model","Reason"],unranked,r=>[modelButton(r.component),utilityStatus(r)]);
    }
  }
  if(mixedTime)html("p","GPU time needs a common device. Open a model profile for its individual measurement.",root,"fine");
  if(!yKey){if(!D.leaderboard.some(utilityStatus))answers();return;}
  if(!matched.length){
    const rank=rankOf(full,"y",lower(yKey));
    const ordered=full.slice().sort((a,b)=>rank.get(a.id)-rank.get(b.id));
    table(root,["Rank","Model",titleOf(yKey)],ordered,r=>[rank.get(r.id),modelButton(r.id),showVal(r.y,yKey)]);
    if(options.length)choose(root,"x-measure","Horizontal axis",entries(options,titleOf),xKey,x=>setState({x}));
    exportRows(root,ordered.map(r=>({model:label(r.id),rank:rank.get(r.id),[yKey]:r.y})),"leaderboard-"+yKey);
    return;
  }
  if(hasGain&&tuningKeys.length)segment(root,"Leaderboard outcome",targets.map(k=>[k,k==="utility"?"Gap closed":titleOf(k)+" beyond fine-tuned E5"]),
    yKey,mode=>setState({mode,sort:""}));
  const grid=node(root,"split");
  const story=node(grid,"card analysis");
  const head=heading(story,"Compare models",xKey==="cost"&&hasGain?"Do costlier models add more?":
    "How does "+titleOf(xKey).toLowerCase()+" relate to "+titleOf(yKey).toLowerCase()+"?");
  const selectRow=node(story,"controls xcontrol");
  const rename=k=>k==="cost"&&!gpuTime?costName:titleOf(k);
  choose(selectRow,"x-measure","Horizontal axis",entries(options,rename),xKey,x=>setState({x}));
  const n=axisRow(active,xKey)?.expected_datasets;
  const need=tuned?count(catalogue.filter(d=>(d.task==="regression")===(tuned[2]==="regression")).length,"dataset"):
    hasGain?count(lead?.eligible_datasets??lead?.datasets??0,"dataset"):"";
  html("span",n?count(n,"dataset")+" for "+titleOf(xKey).toLowerCase()+(hasGain?" · "+need+" for "+(tuned?titleOf(yKey):"lift"):""):
    (xKey==="cost"?gpuTime?hardware.join(", ")+" · whole extraction jobs":costName:"Compare model averages"),selectRow,"muted");
  if(!hasGain)html("p",helpOf(yKey),head);
  const pick=id=>setState({focus:id,peer:id===peer?active:peer});
  if(matched.length<full.length)html("p",count(full.length-matched.length,"model")+
    " lack complete measurements for "+titleOf(xKey).toLowerCase()+". Only complete pairs appear in the plot. A row with a missing value opens its model profile.",story,"fine");
  scatter(story,full,xKey,yKey,active,peer,pick);
  inspect(story,active,peer,xKey,yKey);
  const board=node(grid,"card ranks");
  heading(board,"Leaderboard",hasGain?"How much does each model add?":titleOf(yKey));
  if(tuned){
    html("div",need+" · "+count(preds.length,"predictor")+" · mean "+titleOf(yKey)+" vs fine-tuned E5-small",board,"fine");
  }else if(hasGain){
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
    const row=tuned?null:hasGain?scoreByModel.get(id):axisRow(id,yKey);
    return [row?.ci_low,row?.ci_high];
  };
  const [lo,hi]=extent(sorted.flatMap(r=>[r.y,...interval(r.id)]).filter(finite));
  const labels=node(board,"rankrow titles");
  html("span","#",labels);html("span","Decision model",labels);
  const hdr=(k,t)=>button(labels,t+(state.sort===k||(!sortByX&&k==="y")?" ▾":""),()=>setState({sort:k}),"sort");
  hdr("y",hasGain&&!tuned?"Lift":titleOf(yKey));html("span",tuned?"Change":"Interval",labels);hdr("x",xKey==="cost"?(gpuTime?"GPU s/1k":"Cost"):titleOf(xKey));
  for(const r of sorted){
    const b=button(board,undefined,()=>pick(r.id),"rankrow"+(r.id===peer?" second":""));
    if(!finite(r.x))b.onclick=()=>openProfile(r.id);
    else b.setAttribute("aria-pressed",r.id===active);
    b.dataset.control="pick-"+r.id;
    html("span",rank.get(r.id),b);html("span",label(r.id),b);
    html("strong",showVal(r.y,yKey),b);
    const ci=interval(r.id);strip(b,r.y,tuned?Math.min(lo,0):lo,tuned?Math.max(hi,0):hi,ci,r.y<0?"var(--loss)":"var(--accent)");
    html("span",showVal(r.x,xKey),b);
    b.title=fullLabel(r.id)+(ci.every(finite)?" · "+conf(yKey)+" interval "+ci.map(v=>showVal(v,yKey)).join(" to "):"")+
      (finite(r.x)?"":" · incomplete "+titleOf(xKey)+" · view profile");
    if(ci.every(finite))html("span",conf(yKey)+" interval "+ci.map(v=>showVal(v,yKey)).join(" to "),b,"mobile-ci");
  }
  html("small",tuned?"Positive values mean the predictor improved. Ranks use point estimates. Intervals are unavailable in this summary.":
    "Choose a row with both measurements. Ranks use unrounded scores. The vertical tick marks zero when it falls within the interval scale.",board);
  if(hasGain&&!tuned){
    if(D.minimum_gap===0)html("p","Every positive gap counts after a revision to the rule. A small gap can amplify a small raw gain.",board,"fine");
    tailMessage(board,D.paired_gains.filter(r=>preds.includes(r.predictor)),ranked);
    if(ranked.some(id=>finite(scoreByModel.get(id)?.median_dataset_lift)))
      button(board,"Check sensitivity to predictors and datasets →",
        ()=>goTo("gains",{mode:"matrix",units:"sensitivity"}),"link");
  }
  const links=node(board,"links");
  button(links,"Inspect "+label(active)+" →",()=>openProfile(active),"link");
  exportRows(links,sorted.map(r=>({model:label(r.id),rank:rank.get(r.id),[yKey]:r.y,ci_low:interval(r.id)[0],ci_high:interval(r.id)[1],[xKey]:r.x})),"leaderboard-"+yKey);
  button(links,"Compare two models →",()=>goTo("compare",{focus:active,peer,family:tuned?.[2]}),"link");
}
function comparePage(){
  const pool=baseOrder.filter(id=>groups.A1.keys.some(k=>finite(val(id,k))));
  const active=loadLabel("focus",pool),peer=loadLabel("peer",pool.filter(id=>id!==active));
  banner("Head to head","How do two models differ?",
    "Choose two models to compare their answers. See what each one adds to the same tabular predictor using the same datasets.");
  if(!pool.length||!D.context_scores?.length){
    html("p","No matched comparisons are available in this release.",root,"note");return;
  }
  pairedOverview(active,peer);
}
