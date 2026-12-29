// One mark per model. Keep the coordinate system fixed when selecting a model.
function scatter(box,rows,key,yKey,chosen,peer,select){
  const area=node(box,"scatter"),xName=key==="cost"?(gpuTime?"GPU seconds / 1,000 requests":costName):titleOf(key);
  const pts=rows.filter(p=>finite(p.x)&&finite(p.y));
  if(!pts.length){html("p","No complete pairs for these two measures.",area,"note");return;}
  const width=Math.max(230,Math.floor(area.getBoundingClientRect().width)),small=width<430;
  const left=small?45:55,right=width-17,top=32,bottom=small?221:274,H=bottom+52;
  const svg=el("svg",{width:"100%",viewBox:[0,0,width,H].join(" "),role:"group","aria-label":xName+" and "+titleOf(yKey)+" for "+pts.length+" models"},area);
  const domain=(k,z)=>{
    const a=pts.map(r=>r[z]),[lo,hi]=extent(a,.105);
    if(k==="cost")return [0,hi];
    if(["binary_auc","multiclass_auc","calibration","validity"].includes(k))return [Math.max(0,lo),Math.min(1,hi)];
    return [lo,hi];
  };
  const [x0,x1]=domain(key,"x"),[y0,y1]=domain(yKey,"y");
  const x=scale(x0,x1,left,right),y=scale(y0,y1,bottom,top);
  const tickLabel=(v,k)=>["validity","utility"].includes(k)?pct(v,0):String(v);
  for(const t of ticks(y0,y1,5)){
    el("line",{x1:left,x2:right,y1:y(t),y2:y(t),class:"grid"},svg);
    el("text",{x:left-9,y:y(t)+4,"text-anchor":"end"},svg,tickLabel(t,yKey));
  }
  for(const t of ticks(x0,x1,small?4:6)){
    el("text",{x:x(t),y:bottom+18,"text-anchor":"middle"},svg,tickLabel(t,key));
  }
  el("line",{x1:left,x2:right,y1:bottom,y2:bottom,class:"axis"},svg);
  el("text",{x:left,y:15,class:"axis-label"},svg,titleOf(yKey)+(lower(yKey)?" ↓":" ↑"));
  el("text",{x:(left+right)/2,y:H-5,class:"axis-label","text-anchor":"middle"},svg,xName);
  const frontier=key==="cost"&&yKey==="utility"&&hardware.length===1&&hardware[0]?efficientSet(pts):[];
  if(frontier.length>1)el("path",{d:stairPath(frontier,x,y,right),class:"frontier",fill:"none"},svg);
  const tip=node(area,"tooltip");tip.hidden=true;
  const hover=(r,visible)=>{
    tip.hidden=!visible;
    if(!visible)return;
    tip.textContent=label(r.id)+"  ·  "+showVal(r.x,key)+"  /  "+showVal(r.y,yKey);
    tip.style.left=Math.max(0,Math.min(width-tip.offsetWidth,x(r.x)-tip.offsetWidth/2))+"px";
    tip.style.top=(y(r.y)>68?y(r.y)-tip.offsetHeight-13:y(r.y)+14)+"px";
  };
  // Selection is marked with a halo. Names in the list and picker also reach coincident dots.
  for(const r of [...pts].sort((a,b)=>Number(a.id===chosen)-Number(b.id===chosen))){
    const focus=r.id===chosen,cx=x(r.x),cy=y(r.y);
    const g=el("g",{"data-control":"dot-"+r.id,class:"dot"+(frontier.includes(r)?" efficient":"")+(focus?" picked":""),
      tabindex:"0",role:"button","aria-label":label(r.id)+", "+xName+" "+showVal(r.x,key)+", "+titleOf(yKey)+" "+showVal(r.y,yKey),
      "aria-pressed":String(focus)},svg);
    if(r.id===peer){
      el("rect",{x:cx-7.5,y:cy-7.5,width:15,height:15,rx:2,class:"compare-mark"},g);
    }
    if(focus){
      el("circle",{cx,cy,r:11,class:"halo"},g);
    }
    if(r.id!==peer)el("circle",{cx,cy,r:focus?6.6:5.5,class:"mark"},g);
    el("circle",{cx,cy,r:9,fill:"transparent"},g);
    g.onfocus=g.onmouseenter=()=>hover(r,true);g.onblur=g.onmouseleave=()=>hover(r,false);
    g.onclick=()=>select(r.id);
    g.onkeydown=e=>{if(["Enter"," "].includes(e.key)){e.preventDefault();select(r.id);}};
  }
  const cap=node(box,"under");
  html("small",frontier.length?"Each step marks the best lift at that budget.":"Each dot represents one model. Choose a dot or a row to inspect it.",cap);
  if(frontier.length)button(cap,"Explore frontier →",()=>goTo("frontier",{focus:chosen}),"link");
  button(cap,"SVG ↓",()=>savePlot(svg,"comparison"),"link");
}
function pairedGap(c,other,key){
  const r=D.model_differences.find(r=>r.measure===key&&
    ((r.component_a===c&&r.component_b===other)||(r.component_b===c&&r.component_a===other)));
  if(!r||![r.difference,r.ci_low,r.ci_high].every(finite))return null;
  return r.component_a===c?[r.difference,r.ci_low,r.ci_high]:[-r.difference,-r.ci_high,-r.ci_low];
}
function inspect(box,c,other,k,yKey){
  const line=node(box,"pairing");
  const pick=(key,caption,id,omit)=>{
    const choices=baseOrder.filter(d=>d!==omit&&finite(val(d,k))&&finite(val(d,yKey)));
    if(choices.length)choose(line,key,caption,entries(choices,label),id,v=>{
      const changes={[key]:v};
      if(key==="focus"&&v===other)changes.peer=c;
      setState(changes);
    });
  };
  pick("focus","●  Selected model",c);pick("peer","■  Compare with",other,c);
  const body=node(box,"pairDetails");
  const diff=pairedGap(c,other,yKey);
  for(const id of [c,other].filter(Boolean)){
    const row=node(body,"pairline");
    modelButton(id)(row);
    html("b",showVal(val(id,k),k),row);html("strong",showVal(val(id,yKey),yKey),row);
  }
  const explain=helpOf(k)+" "+(k==="cost"&&gpuTime&&!mixedTime&&hardware.length?hardware.join(", ").toUpperCase()+".":"");
  const cols=node(body,"pairline muted");cols.prepend(node(null));html("span",titleOf(k),cols);html("span",titleOf(yKey),cols);
  body.prepend(cols);
  if(diff){
    const points=yKey==="utility"||yKey==="validity";
    const show=points?v=>delta(v*100,1):v=>delta(v);
    html("p","Difference in "+titleOf(yKey).toLowerCase()+" "+show(diff[0])+(points?" percentage points":"")+
      " · paired "+conf(yKey)+" interval ["+show(diff[1])+", "+show(diff[2])+"]. "+
      (diff[1]<=0&&diff[2]>=0?"The interval includes zero, so the order is uncertain.":"These are descriptive comparisons."),body,"pairNote");
  }
  const help=more(box,"How to interpret this comparison");
  html("p",explain,help);html("p",helpOf(yKey),help);
  html("p","Each axis uses the datasets applicable to that measure. Comparing model averages can reveal patterns but cannot establish effects within a dataset. Intervals use paired resampling of datasets without multiple-comparison adjustment.",help);
}
