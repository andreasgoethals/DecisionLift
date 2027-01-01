// The frontier uses complete measurements for one metric and one cost basis.
// Always find efficient points on the full cohort before zooming or hiding labels.
function efficientSet(points){
  return points.filter(r=>!points.some(p=>p.x<=r.x&&p.y>=r.y&&(p.x<r.x||p.y>r.y)))
    .sort((a,b)=>a.x-b.x);
}
function stairPath(points,x,y,end){
  return points.map((p,i)=>i?"H"+x(p.x)+"V"+y(p.y):"M"+x(p.x)+","+y(p.y)).join("")+
    (points.length&&end!=null?"H"+end:"");
}
function priceScenario(box,price){
  const field=html("label","USD per B200 hour",box);
  const input=html("input",undefined,field);
  Object.assign(input,{id:"hourly",type:"number",value:String(price),min:"0.01",max:"999",step:"0.01"});
  input.required=true;
  const submit=()=>{
    if(input.reportValidity()&&input.valueAsNumber!==price)setState({rate:input.value});
  };
  input.onchange=submit;
  input.onkeydown=e=>{if(e.key==="Enter")submit();};
}
// A dated, editable scenario. No live prices or cluster accounting enter the ranking.
const b200Reference={
  date:"21 Dec 2026",
  offers:[
    ["Hyperstack",7.00,"https://www.hyperstack.cloud/gpu-pricing","www.hyperstack.cloud"],
    ["Lambda",7.99,"https://lambda.com/instances","lambda.com"],
    ["Nebius",8.50,"https://nebius.com/prices","nebius.com"],
    ["Crusoe",8.50,"https://www.crusoe.ai/cloud/pricing","www.crusoe.ai"],
    ["Runpod",10.79,"https://www.runpod.io/pricing","www.runpod.io"],
    ["CoreWeave",14.38,"https://www.coreweave.com/pricing","www.coreweave.com"],
  ]
};
function referenceRate(){
  return Math.round(100*median(b200Reference.offers.map(offer=>offer[1])))/100;
}
function marketNote(box){
  const note=html("p","Reference on "+b200Reference.date+" · $"+referenceRate().toFixed(2)+
    " per B200 hour, the median of "+b200Reference.offers.length+" on-demand list rates. ",box,"fine");
  for(const [name,rate,url,site] of b200Reference.offers){
    if(note.children.length)note.append(" · ");
    linkOut(html("a",name+" $"+rate.toFixed(2)+" ↗",note),url,site);
  }
  note.append(". We divide multi-GPU prices by device count. Bundled CPU and memory vary. Allocated GPU seconds × hourly rate ÷ 3,600 estimates the rental price of whole extraction jobs. It excludes training, idle capacity, storage and discounts. Hosted APIs need separate billing records.");
}
function frontierDevices(measure){
  const paired=costRows.filter(r=>baseOrder.includes(r.component)&&r[D.cost_metric]>0&&finite(val(r.component,measure)));
  return [...new Set(paired.map(r=>deviceName(r.hardware)))];
}
function costScores(measure,usd=false,price=0){
  const hardware=frontierDevices(measure);
  const rows=[];
  if(!D.cost_metric||hardware.length!==1||!hardware[0])return rows;
  if(usd&&(!gpuTime||hardware[0]!=="B200"))return rows;
  for(const id of baseOrder){
    const c=D.cost.find(t=>t.component===id&&t.kind==="decision"&&t.hardware?.trim().toUpperCase()===hardware[0]);
    const raw=c?.[D.cost_metric],y=val(id,measure);
    if(!finite(raw)||raw<=0||!finite(y))continue;
    rows.push({id,x:usd?raw*price/3600:raw,y,raw});
  }
  return rows;
}
function frontier(){
  banner("Efficiency frontier    /    Extraction cost","What fits your compute budget?",
    "The steps show the highest observed score within each budget. Time includes setup, inference, I/O and interrupted allocations in the reviewed campaign. Select a point to inspect it.");
  const measures=["utility",...tuningKeys,"binary_auc","multiclass_auc","regression_rho","validity"].filter(k=>scoreKeys.includes(k)||tuningKeys.includes(k));
  if(!measures.length){html("p","This release has no eligible performance measurements.",root,"note");return;}
  const measure=loadLabel("measure",measures),hardware=frontierDevices(measure);
  const market=gpuTime&&hardware[0]==="B200";
  const units=market?loadLabel("units",["gpu","usd"]):"gpu";
  const usd=units==="usd",rate=Number(state.rate);
  const price=rate>=.01&&rate<=999&&Math.abs(rate*100-Math.round(rate*100))<1e-8?rate:referenceRate();
  const axis=loadLabel("scale",["linear","log"]),names=loadLabel("marks",["frontier","all","focus"]);
  const plotMode=loadLabel("view",["all","detail"]);
  const unit=usd?"Illustrative rental in USD":gpuTime?"Allocated "+hardware[0]+" seconds":costName;
  const priceOf=x=>usd?"$"+fmt(x,x<.01?5:3):gpuTime?fmt(x,1)+" s":fmt(x,4);
  const description=k=>k==="utility"?"Gap closed":extraScores[k]?titleOf(k)+" over fine-tuned E5":
    "A"+(k==="validity"?"2":"1")+" · "+titleOf(k);
  const card=node(root,"card budget");
  const controls=node(card,"front-controls");
  choose(controls,"front-score","Outcome",entries(measures,description),measure,measure=>setState({measure,zoom:""}));
  if(hardware.length!==1||!hardware[0]){
    html("p",hardware.length?"This outcome needs a common, recorded device.":"No paired cost and score measurements.",card,"note");return;
  }
  if(market)choose(controls,"front-cost","Cost per 1,000 requests",[["gpu","B200 time"],["usd","Market estimate · USD"]],units,units=>setState({units}));
  if(usd)priceScenario(controls,price);
  choose(controls,"front-scale","Cost scale",[["linear","Linear"],["log","Logarithmic"]],axis,scale=>setState({scale}));
  choose(controls,"front-labels","Model labels",[["frontier","On frontier"],["all","All models"],["focus","Selected model"]],names,marks=>setState({marks}));
  if(usd)marketNote(card);
  const rows=costScores(measure,usd,price);
  if(!rows.length){html("p","No matched cost and score measurements.",card,"note");return;}
  const best=efficientSet(rows),selected=rows.find(p=>p.id===state.focus)||best[best.length-1];
  const zoom=Number(loadLabel("zoom",["1","2","3","4"]));
  const top=node(card,"front-top"),header=node(top);
  html("h2",unit+(gpuTime?" per 1,000 requests":""),header);
  html("p",rows.length+" of "+models.length+" models with both measures · "+best.length+" on the frontier · Upper left is better",header,"muted");
  const tools=node(top,"front-tools");
  const key=(name,action,desc)=>{
    const b=button(tools,name,action);
    b.title=desc;b.setAttribute("aria-label",desc);b.dataset.control="front-"+name;return b;
  };
  key("Frontier detail",()=>setState({view:"detail",zoom:"1"}),"Focus on the efficient range").setAttribute("aria-pressed",plotMode==="detail");
  key("−",()=>setState({zoom:String(zoom-1)}),"Zoom out").disabled=zoom===1;
  key("+",()=>setState({zoom:String(zoom+1)}),"Zoom in around the selected model").disabled=zoom===4;
  key("Fit all",()=>setState({view:"all",zoom:"1"}),"Show every measured model");
  const area=node(card,"front-plot");
  const svg=plotFrontier(area,{rows,best,measure,axis,names,selected,zoom,plotMode,priceOf,unit});
  key("SVG ↓",()=>savePlot(svg,"frontier-"+measure+"-"+units),"Download frontier as SVG");
  const bar=node(card,"front-info");
  choose(bar,"front-model","Selected model",entries(rows.map(r=>r.id),label),selected.id,focus=>setState({focus}));
  const facts=node(bar,"front-facts");
  html("strong",showVal(selected.y,measure)+"  ·  "+priceOf(selected.x),facts);
  const alternative=best.filter(p=>p.x<=selected.x).at(-1);
  html("span",best.includes(selected)?"On the frontier for the observed scores. Sampling uncertainty can change the order.":
    label(alternative.id)+" reaches "+showVal(alternative.y,measure)+" for "+priceOf(alternative.x)+" at the same or lower cost.",facts);
  if(measure==="utility"){
    const other=best.at(-1)===selected?best.at(-2):best.at(-1);
    const diff=other&&pairedGap(selected.id,other.id,measure);
    if(diff)html("small","Gap closed vs "+label(other.id)+" · "+delta(100*diff[0],2)+" pp · paired "+conf(measure)+
      " interval ["+delta(100*diff[1],2)+", "+delta(100*diff[2],2)+"] pp."+
      (diff[1]<=0&&diff[2]>=0?" The interval includes zero.":""),facts);
  }
  button(bar,"Model profile →",()=>openProfile(selected.id),"link");
  exportRows(bar,rows.map(r=>({component:r.id,model:label(r.id),[measure]:r.y,frontier:best.includes(r),hardware:hardware[0],[D.cost_metric]:r.raw,
    ...(usd?{usd_per_b200_hour:price,estimated_usd_per_1000:r.x}:{})})),"frontier-"+measure);
  html("p",helpOf(measure)+" Costs cover the full extraction workload. One row can need several requests. Repeated inputs can share one answer. Small differences in the plotted averages may be within sampling uncertainty.",card,"fine");
}
function plotFrontier(box,{rows,best,measure,axis,names,selected,zoom,plotMode,priceOf,unit}){
  const w=Math.max(210,Math.floor(box.getBoundingClientRect().width)),small=w<540;
  const h=small?365:425,l=small&&!extraScores[measure]?44:62,t=36,r=w-(small?14:35),b=h-56,log=axis==="log";
  const svg=el("svg",{width:"100%",viewBox:[0,0,w,h].join(" "),role:"group","aria-label":titleOf(measure)+" versus "+unit},box);
  const scope=plotMode==="detail"?best:rows,xf=v=>log?Math.log(v):v;
  function limits(k,convert){
    const vals=scope.map(p=>convert(p[k])),lo=Math.min(...vals),hi=Math.max(...vals);
    const span=(hi-lo||Math.max(Math.abs(hi)*.2,.01));
    const a=lo-span*(small?.15:.07),z=hi+span*(small?.15:.08);
    if(zoom===1)return [a,z];
    const radius=(z-a)/2**zoom,mid=Math.max(a+radius,Math.min(z-radius,convert(selected[k])));
    return [mid-radius,mid+radius];
  }
  const [x0,x1]=limits("x",xf),[y0,y1]=limits("y",v=>v);
  const sx=scale(x0,x1,l,r),x=v=>sx(xf(v)),y=scale(y0,y1,b,t);
  const visible=p=>x(p.x)>=l&&x(p.x)<=r&&y(p.y)>=t&&y(p.y)<=b;
  const inside=rows.filter(visible);
  for(const v of ticks(y0,y1,7)){
    el("line",{x1:l,x2:r,y1:y(v),y2:y(v),class:"grid"},svg);
    el("text",{x:l-7,y:y(v)+4,"text-anchor":"end"},svg,
      ["utility","validity"].includes(measure)?pct(v,y1-y0<.08?1:0):fmt(v,y1-y0<.005?5:y1-y0<.05?4:2));
  }
  const min=log?Math.exp(x0):x0,max=log?Math.exp(x1):x1;
  let last=-100;
  const step=Math.max(3,Math.floor((r-l)/64));
  for(const v of ticks(min,max,log?step*2:step)){
    if(v<=0||x(v)-last<53||x(v)>w-21)continue;
    last=x(v);
    el("line",{x1:x(v),x2:x(v),y1:t,y2:b,class:"grid"},svg);
    el("text",{x:x(v),y:b+18,"text-anchor":"middle"},svg,String(+v.toPrecision(4)));
  }
  el("text",{x:l,y:18,class:"axis-label"},svg,titleOf(measure)+" ↑");
  el("text",{x:(l+r)/2,y:h-9,"text-anchor":"middle",class:"axis-label"},svg,unit+(gpuTime?" / 1,000 requests":""));
  const clip=el("clipPath",{id:"frontier-window"},el("defs",{},svg));
  el("rect",{x:l,y:t,width:r-l,height:b-t},clip);
  const path=stairPath(best,x,y,Math.max(r,x(best.at(-1).x)));
  el("path",{d:path,fill:"none",stroke:"var(--accent)","stroke-width":1.8,"stroke-dasharray":"5 4","clip-path":"url(#frontier-window)"},svg);
  const tip=node(box,"tooltip");tip.hidden=true;
  const show=p=>{
    tip.hidden=false;
    const interval=measure==="utility"?scoreByModel.get(p.id):axisRow(p.id,measure);
    const ci=[interval?.ci_low,interval?.ci_high];
    tip.textContent=label(p.id)+" · "+priceOf(p.x)+" · "+showVal(p.y,measure)+
      (ci.every(finite)?" · "+conf(measure)+" interval "+ci.map(v=>showVal(v,measure)).join(" to "):"");
    tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,x(p.x)-tip.offsetWidth/2))+"px";
    tip.style.top=(y(p.y)>80?y(p.y)-tip.offsetHeight-13:y(p.y)+14)+"px";
  };
  const collision=inside.map(p=>[x(p.x)-11,y(p.y)-10,x(p.x)+11,y(p.y)+10]);
  // Label the selection first. Test measured text boxes against the dots and prior labels.
  for(const p of [selected,...best,...inside.filter(p=>!best.includes(p))].filter((p,i,a)=>a.indexOf(p)===i)){
    if(!visible(p)||(p!==selected&&names!=="all"&&(!best.includes(p)||names==="focus")))continue;
    const tag=el("text",{class:"front-name"},svg,label(p.id));
    const size=tag.getComputedTextLength(),cx=x(p.x),cy=y(p.y);
    let ok=false;
    for(const dy of [0,-19,20,-38,39,-56,57]){
      for(const dx of [13,-size-13,...(dy?[-size/2]:[])]){
        const a=cx+dx,z=cy+dy;
        if(a<l||a+size>r+6||z<t+4||z>b-4)continue;
        if(collision.some(([x0,y0,x1,y1])=>a<x1&&a+size>x0&&z+8>y0&&z-8<y1))continue;
        tag.setAttribute("x",a);tag.setAttribute("y",z+4);
        collision.push([a-5,z-9,a+size+5,z+9]);
        if(dy)el("line",{x1:cx,y1:cy,x2:Math.min(a+size,Math.max(cx,a)),y2:z-Math.sign(dy)*7,stroke:"var(--muted)","stroke-width":.7},svg);
        ok=true;break;
      }
      if(ok)break;
    }
    if(!ok)tag.remove();
  }
  for(const p of [...inside].sort((a,b)=>Number(a===selected)-Number(b===selected))){
    const cx=x(p.x),cy=y(p.y),chosen=p===selected;
    const g=el("g",{tabindex:"0",role:"button",class:"front-dot","aria-pressed":chosen,"data-control":"cost-"+p.id,
      "aria-label":[label(p.id),priceOf(p.x),showVal(p.y,measure),best.includes(p)?"on frontier":""].join(" ")},svg);
    if(chosen)el("circle",{cx,cy,r:11,stroke:"var(--blue)","stroke-width":1.8,fill:"var(--wash)"},g);
    el("circle",{cx,cy,r:best.includes(p)?6.5:5,fill:best.includes(p)?"var(--accent)":"var(--blue)",stroke:"var(--paper)",
      "stroke-width":1.5,opacity:best.includes(p)||chosen?1:.73},g);
    el("circle",{cx,cy,r:10,fill:"transparent"},g);
    g.onfocus=g.onmouseenter=()=>show(p);
    g.onblur=g.onmouseleave=()=>{tip.hidden=true;};
    g.onclick=()=>setState({focus:p.id});
    g.onkeydown=e=>{if(["Enter"," "].includes(e.key)){e.preventDefault();g.onclick();}};
  }
  const key=node(box,"front-key");
  html("span","Efficient",key);html("span","Alternative",key);
  html("small",inside.length+" of "+rows.length+" in view"+(visible(selected)?"":" · Selection outside view"),key);
  return svg;
}
