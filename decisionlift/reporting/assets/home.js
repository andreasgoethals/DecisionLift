function ranking(){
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
  banner("Leaderboard","Which models supply the most useful features?",
    "Lift measures how much of the gap to a perfect score closes when we add decision features to structured inputs and text availability. Moving from 0.80 to 0.85 closes 25% of that gap.");
  if(!models.length){html("p","This release contains no measured decision models.",root,"note");return;}
  if(!yKey||!matched.length){answers();return;}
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
  button(links,"Compare two models →",()=>goTo("compare",{focus:active,peer}),"link");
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
