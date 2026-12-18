// -- summary: the release at a glance -------------------------------------------------------
// Every number here is read from the published tables. Nothing is re-estimated in the browser.
const HOME_KEYS=["binary_auc","multiclass_auc","regression_rho","calibration","validity","stability","field_order","option_order","cost","utility"];
const homeKeys=HOME_KEYS.filter(k=>MEASURES[k]?.has && observed.some(c=>finite(MEASURES[k].values[c])));
const homeGroup=k=>k==="utility"?"b":k==="cost"?"cost":metricGroup(k);
const homeTone=k=>({a1:"var(--blue)",a2:"var(--teal)",a3:"var(--violet)",cost:"var(--orange)",b:"var(--accent)"})[homeGroup(k)]||"var(--ink)";
const homeDigits=k=>k==="cost"?1:3;
const homeLevel=k=>+(100*(D.confidence_levels?.[k==="utility"?"utility":"behaviour"]??.95)).toPrecision(6)+"%";
const homeDifferences=new Map((D.model_differences||[]).filter(r=>finite(r.difference))
  .map(r=>[r.measure+"|"+r.component_a+"|"+r.component_b,r]));
// Paired difference a − b on one measure, using the release's shared bootstrap draws over datasets.
function pairedGap(k,a,b){
  const forward=homeDifferences.get(k+"|"+a+"|"+b);
  if(forward)return {d:forward.difference,lo:forward.ci_low,hi:forward.ci_high,n:forward.datasets};
  const back=homeDifferences.get(k+"|"+b+"|"+a);
  if(!back)return null;
  return {d:-back.difference,lo:finite(back.ci_high)?-back.ci_high:null,hi:finite(back.ci_low)?-back.ci_low:null,n:back.datasets};
}
// "clear" means the interval of the paired difference excludes zero in the preferred direction.
function clearlyAhead(k,a,b){
  const g=pairedGap(k,a,b);
  if(!g||!finite(g.lo)||!finite(g.hi))return null;
  return MEASURES[k].better==="lower"?g.hi<0:g.lo>0;
}
function rankedOn(k){
  const m=MEASURES[k],sign=m.better==="lower"?1:-1;
  return observed.filter(c=>finite(m.values[c])).sort((a,b)=>sign*(m.values[a]-m.values[b])||label(a).localeCompare(label(b)));
}
function interval(k,c){
  if(k==="utility"){const r=D.leaderboard.find(x=>x.component===c);return [r?.ci_low,r?.ci_high];}
  const r=axes.get(c+"|"+k);return [r?.ci_low,r?.ci_high];
}
function coverage(k,c){
  if(k==="utility")return D.leaderboard.find(x=>x.component===c)?.datasets;
  return axes.get(c+"|"+k)?.datasets;
}
function percentile(k){
  // Direction-aware mid-rank percentile: 1 is the best value in the column, 0 the worst.
  const order=rankedOn(k),m=MEASURES[k],out=new Map();
  if(order.length<2)return out;
  for(const c of order){
    const v=m.values[c],better=order.filter(x=>m.better==="lower"?m.values[x]<v:m.values[x]>v).length;
    const same=order.filter(x=>m.values[x]===v).length;
    out.set(c,1-(better+(same-1)/2)/(order.length-1));
  }
  return out;
}
function heat(p){
  if(!finite(p))return "";
  const t=Math.abs(p-.5)*2;
  return "color-mix(in srgb,var("+(p>=.5?"--teal":"--orange")+") "+Math.round(8+t*46)+"%,var(--bg))";
}
function strip(parent,k,highlight,width=260,height=26){
  const m=MEASURES[k],values=observed.map(c=>[c,m.values[c]]).filter(([,v])=>finite(v));
  if(!values.length)return;
  const vs=values.map(([,v])=>v);
  const [lo,hi]=m.log?[Math.min(...vs)/1.15,Math.max(...vs)*1.15]:extent(vs,.08);
  const x=m.better==="lower"?scale(lo,hi,width-6,6,m.log):scale(lo,hi,6,width-6,m.log);
  const svg=el("svg",{viewBox:"0 0 "+width+" "+height,class:"strip",role:"img","aria-label":caption(k)+" across models"},parent);
  el("line",{x1:6,x2:width-6,y1:height/2,y2:height/2,class:"grid"},svg);
  const median=answerMedian(vs.slice().sort((a,b)=>a-b));
  el("line",{x1:x(median),x2:x(median),y1:4,y2:height-4,class:"median"},svg);
  for(const [c,v] of values)if(c!==highlight)
    el("title",{},el("circle",{cx:x(v),cy:height/2,r:3.6,class:"other"},svg),label(c)+" · "+fmt(v,homeDigits(k)));
  if(finite(m.values[highlight]))
    el("title",{},el("circle",{cx:x(m.values[highlight]),cy:height/2,r:6,fill:homeTone(k),class:"lead"},svg),
      label(highlight)+" · "+fmt(m.values[highlight],homeDigits(k)));
  const ends=html("div",undefined,parent,"strip-ends");
  const [worst,best]=m.better==="lower"?[Math.max(...vs),Math.min(...vs)]:[Math.min(...vs),Math.max(...vs)];
  html("span",(m.better==="lower"?"worst ":"lowest ")+fmt(worst,homeDigits(k)),ends);
  html("span","median "+fmt(median,homeDigits(k)),ends);
  html("span",(m.better==="lower"?"best ":"highest ")+fmt(best,homeDigits(k)),ends);
}

const homeMeasure=byId("home-measure");
for(const k of homeKeys)option("home-measure",k,caption(k));
homeMeasure.value=homeKeys.includes("utility")?"utility":homeKeys.includes("validity")?"validity":homeKeys[0]||"";
homeMeasure.onchange=()=>drawHome();

// -- findings -------------------------------------------------------------------------------
function findingCards(box){
  box.replaceChildren();
  const cards=[];
  const pick=(...ks)=>ks.find(k=>MEASURES[k]?.has&&rankedOn(k).length>1);
  const accuracy=pick("multiclass_auc","binary_auc","regression_rho");
  if(accuracy)cards.push([accuracy,({multiclass_auc:"Highest multiclass AUC",binary_auc:"Highest binary AUC",
    regression_rho:"Highest rank correlation"})[accuracy],"A1 · answer quality"]);
  if(pick("validity"))cards.push(["validity","Follows swapped meanings best","A2 · meaning check"]);
  if(pick("stability"))cards.push(["stability","Least moved by rewording","A2 · wording"]);
  if(pick("calibration")&&cards.length<3)cards.push(["calibration","Best calibrated","A1 · calibration"]);
  if(pick("cost")&&hardware.length===1)cards.push(["cost","Lowest extraction time","Extraction cost"]);
  if(pick("utility"))cards.unshift(["utility","Largest predictive gain","B · added value"]);
  for(const [k,title,eyebrow] of cards){
    const order=rankedOn(k),lead=order[0],m=MEASURES[k];
    const card=action(box,undefined,()=>{homeMeasure.value=k;drawHome();byId("home-ranking").scrollIntoView({block:"start",behavior:"smooth"});},"finding");
    card.style.setProperty("--tone",homeTone(k));
    card.setAttribute("aria-label",title+": "+label(lead)+" "+fmt(m.values[lead],homeDigits(k))+". Show the full ranking.");
    html("span",eyebrow,card,"eyebrow");
    html("span",title,card,"finding-title");
    const who=html("span",undefined,card,"finding-model");
    html("i",undefined,who,"dot").style.background=color(lead);
    const joint=order.filter(c=>m.values[c]===m.values[lead]);
    html("b",label(lead)+(joint.length>1?" + "+(joint.length-1)+" tied":""),who).title=fullLabel(lead);
    const value=html("span",undefined,card,"finding-value");
    html("strong",fmt(m.values[lead],homeDigits(k)),value);
    html("span",caption(k)+(m.better==="lower"?" · lower is better":""),value);
    let context;
    if(k==="cost"){
      const worst=m.values[order.at(-1)];
      context=m.values[lead]>0?label(order.at(-1))+" took "+fmt(worst/m.values[lead],1)+"× as long per request":
        "Measured on "+hardware.join(", ");
    }else{
      const tied=order.slice(1).filter(c=>clearlyAhead(k,lead,c)===false).length;
      const known=order.slice(1).filter(c=>clearlyAhead(k,lead,c)!==null).length;
      context=known?(tied?tied+" of "+known+" paired "+homeLevel(k)+" intervals include zero":
        "Ahead in all "+known+" paired comparisons at "+homeLevel(k)):
        "Next is "+label(order[1])+" at "+fmt(m.values[order[1]],homeDigits(k));
      const n=coverage(k,lead);
      if(finite(n))context+=" · "+n+" dataset"+(n===1?"":"s");
    }
    html("span",context,card,"finding-context");
    strip(card,k,lead);
  }
  if(!cards.length)note(box,"No model has a complete measurement in this release yet.");
}

// -- ranking with intervals and a tie group ---------------------------------------------------
function drawRanking(){
  const box=byId("home-chart");box.replaceChildren();
  const chips=byId("home-chips");chips.replaceChildren();
  for(const k of homeKeys){
    const b=action(chips,caption(k),()=>{homeMeasure.value=k;drawHome();},"chip");
    b.style.setProperty("--tone",homeTone(k));
    b.setAttribute("aria-pressed",String(k===homeMeasure.value));
  }
  const k=homeMeasure.value,m=MEASURES[k];
  byId("home-ranking-key").textContent=k==="cost"?"Recorded GPU time per 1,000 requests":
    "Lines show dataset bootstrap intervals. Shading compares each model with the leader.";
  if(!m?.has){note(box,"Choose a measured quantity.");return;}
  byId("home-measure-info").textContent=(axisInfo[k]||m.name)+" "+(m.better==="lower"?"Lower is better.":"Higher is better.");
  const order=rankedOn(k),lead=order[0],digits=homeDigits(k);
  const W=Math.max(320,Math.min(1180,box.clientWidth||900)),small=W<640;
  const rowH=small?30:27,left=small?118:200,right=small?58:150,top=22,H=top+order.length*rowH+30;
  const bounds=order.flatMap(c=>[m.values[c],...interval(k,c)]).filter(finite);
  const [lo,hi]=m.log?[Math.min(...bounds)/1.2,Math.max(...bounds)*1.2]:extent(bounds,.04);
  const x=scale(lo,hi,left,W-right,m.log);
  const svg=el("svg",{viewBox:"0 0 "+W+" "+H,role:"group","aria-label":"Models ranked by "+caption(k)},box);
  const tickValues=m.log?[10,20,50,100,200,500,1000].filter(v=>v>=lo&&v<=hi):ticks(lo,hi,small?4:6);
  tickValues.forEach(t=>{
    el("line",{x1:x(t),x2:x(t),y1:top-6,y2:H-26,class:"grid"},svg);
    el("text",{x:x(t),y:H-10,"text-anchor":"middle",class:"tick"},svg,+t.toPrecision(4));
  });
  const vs=order.map(c=>m.values[c]).sort((a,b)=>a-b),median=answerMedian(vs);
  el("line",{x1:x(median),x2:x(median),y1:top-10,y2:H-26,class:"median"},svg);
  el("text",{x:x(median),y:top-12,"text-anchor":"middle",class:"tick"},svg,"median "+fmt(median,digits));
  const readout=byId("home-readout");
  let tieCount=0,rank=0;
  order.forEach((c,i)=>{
    const y=top+i*rowH+rowH/2,v=m.values[c],[a,b]=interval(k,c);
    if(i===0||v!==m.values[order[i-1]])rank=i+1;
    const tied=i===0||clearlyAhead(k,lead,c)===false;
    if(tied&&i>0)tieCount++;
    const g=el("g",{class:"rank-row"+(tied?" tied":"")},svg);
    el("rect",{x:0,y:y-rowH/2+1,width:W,height:rowH-2,rx:6,class:"row-bg"},g);
    el("text",{x:8,y:y+4,class:"rank"},g,"#"+rank);
    el("circle",{cx:small?36:44,cy:y,r:4.5,fill:color(c)},g);
    const name=label(c);
    el("text",{x:small?46:56,y:y+4,class:"name"},g,name.length>(small?10:22)?name.slice(0,small?9:21)+"…":name);
    if(finite(a)&&finite(b))el("line",{x1:x(a),x2:x(b),y1:y,y2:y,class:"whisker",stroke:homeTone(k)},g);
    el("circle",{cx:x(v),cy:y,r:i===0?7:5.5,fill:homeTone(k),class:"point"},g);
    el("text",{x:W-right+12,y:y+4,class:"value"},g,fmt(v,digits));
    if(!small){
      const n=coverage(k,c);
      el("text",{x:W-right+68,y:y+4,class:"tick"},g,(finite(n)?n+" ds":"")+(tied&&i>0?" · ≈ #1":i===0?" · leader":""));
    }
    const desc=label(c)+" · rank "+rank+" of "+order.length+" · "+caption(k)+" "+fmt(v,digits)+
      (finite(a)&&finite(b)?" · "+homeLevel(k)+" interval "+fmt(a,digits)+" to "+fmt(b,digits):"")+
      (i>0?(tied?" · not clearly different from "+label(lead):clearlyAhead(k,lead,c)?" · clearly behind "+label(lead):""):"");
    enableMark(g,desc+" · open the model profile",()=>openProfile(c));
    g.addEventListener("mouseenter",()=>{readout.textContent=desc;});
    g.addEventListener("focus",()=>{readout.textContent=desc;});
  });
  const paired=order.slice(1).filter(c=>clearlyAhead(k,lead,c)!==null).length;
  readout.textContent=paired?
    "For "+tieCount+" of "+paired+" comparisons with "+label(lead)+", the paired "+homeLevel(k)+
    " interval includes zero. These comparisons are descriptive and unadjusted for multiple testing.":
    k==="cost"?"Recorded extraction time on "+(hardware.join(", ")||"the reported hardware")+". Select a model for details.":
    "Lines show "+homeLevel(k)+" bootstrap intervals over datasets. Select a row for the model profile.";
  const partial=D.behaviour.filter(r=>r.axis===k&&r.status==="partial"&&finite(r.observed_value));
  const missing=byId("home-unranked");missing.replaceChildren();
  if(partial.length){
    html("b","Not ranked (incomplete coverage): ",missing);
    html("span",partial.map(r=>label(r.component)+" "+fmt(r.observed_value,digits)+" on "+r.datasets+"/"+r.expected_datasets).join(" · "),missing);
  }
  const deeper=byId("home-deeper");deeper.replaceChildren();
  if(matrixKeys.includes(k))action(deeper,"Per-dataset scores →",()=>openMatrix(k));
  action(deeper,"Model overview table →",()=>{scoreView("overview");navigate("comparison");});
  if(order.length>1)action(deeper,"Compare "+label(order[0])+" and "+label(order[1])+" →",()=>openPair(order[0],order[1]));
}

// -- scorecard: every model on every measure ---------------------------------------------------
let homeSort={key:homeKeys.includes("utility")?"utility":"name",lower:false};
function drawScorecard(){
  const box=byId("home-scorecard");box.replaceChildren();
  const cols=homeKeys;
  if(!cols.length&&!hasGeometry&&!hasProfile){note(box,"No measured columns yet.");return;}
  // Published release columns that are not ranked measures: an equal-weight average and the A3 similarity.
  const extra=[...(hasProfile?[{key:"a1_a2_relative",group:"both",title:"A1+A2",digits:1,bar:true,
      tip:"Descriptive 0–100 mean of A1 and A2. Each group has half the weight. A3 has no preferred direction."}]:[]),
    ...(hasGeometry?[{key:"a3_similarity",group:"a3",title:"Distance ρ",digits:3,
      tip:"A3: rank correlation between distances among answers and distances among text embeddings. Descriptive: no preferred direction."}]:[])];
  const special=k=>extra.find(x=>x.key===k);
  const shades=new Map(cols.map(k=>[k,percentile(k)]));
  const costComparable=hardware.length<=1;
  const value=(k,c)=>special(k)?answerRecords.get(c)?.[k]:MEASURES[k].values[c];
  const rows=observed.slice();
  const {key,lower}=homeSort;
  rows.sort((a,b)=>{
    if(key==="name")return (lower?1:-1)*label(a).localeCompare(label(b));
    const x=value(key,a),y=value(key,b);
    if(!finite(x)||!finite(y))return Number(!finite(x))-Number(!finite(y));
    return (lower?x-y:y-x)||label(a).localeCompare(label(b));
  });
  const table=html("table",undefined,box,"scorecard");
  const thead=html("thead",undefined,table);
  const groups=html("tr",undefined,thead,"groups");
  html("th","",groups);
  const tones={b:"var(--accent)",a1:"var(--blue)",a2:"var(--teal)",a3:"var(--violet)",cost:"var(--orange)",both:"var(--ink)"};
  const inGroup=g=>[...extra.filter(e=>e.group===g).map(e=>e.key),...cols.filter(k=>homeGroup(k)===g)];
  const sequence=[["b","B · Gain"],["both","A1 + A2"],["a1","A1 · Answer quality"],["a2","A2 · Robustness"],["a3","A3"],["cost","Cost"]];
  for(const [g,title] of sequence){
    const n=inGroup(g).length;if(!n)continue;
    const th=html("th",title,groups);th.colSpan=n;th.style.setProperty("--tone",tones[g]);
  }
  const head=html("tr",undefined,thead);
  const ordered=sequence.flatMap(([g])=>inGroup(g));
  const sortButton=(th,k,text,tip,lowerFirst)=>{
    const b=action(th,text,()=>{homeSort=homeSort.key===k?{key:k,lower:!homeSort.lower}:{key:k,lower:lowerFirst};drawScorecard();});
    b.title=tip;
    th.setAttribute("aria-sort",homeSort.key===k?(homeSort.lower?"ascending":"descending"):"none");
  };
  sortButton(html("th",undefined,head),"name","Model","Sort by name",true);
  for(const k of ordered){
    const e=special(k),th=html("th",undefined,head);
    th.style.setProperty("--tone",e?tones[e.group]:homeTone(k));
    const dir=e?(e.group==="a3"?"":" ↑"):MEASURES[k].better==="lower"?" ↓":" ↑";
    sortButton(th,k,(e?e.title:caption(k))+dir,e?e.tip:(axisInfo[k]||MEASURES[k].name)+" "+preferredDirection(k)+".",
      !e&&MEASURES[k].better==="lower");
    const n=e?(e.group==="a3"?D.dataset_count:null):k==="utility"?
      D.leaderboard.find(r=>finite(r.utility))?.datasets:D.behaviour.find(r=>r.axis===k)?.expected_datasets;
    if(finite(n))html("small","n = "+n,th);
  }
  const body=html("tbody",undefined,table);
  for(const c of rows){
    const tr=html("tr",undefined,body);
    const name=html("th",undefined,tr);name.scope="row";
    const nb=action(name,undefined,()=>openProfile(c),"model-link");
    html("i",undefined,nb,"dot").style.background=color(c);
    html("span",label(c),nb);
    const meta=modelIndex.get(c);
    if(meta?.provider)html("small",meta.provider,nb);
    nb.title=fullLabel(c)+" · open the model profile";
    for(const k of ordered){
      const td=html("td",undefined,tr),v=value(k,c),e=special(k);
      const r=e?null:axes.get(c+"|"+k);
      const digits=e?e.digits:k==="cost"?1:3;
      if(!finite(v)){
        td.className="missing";
        td.textContent=r?.status==="partial"?r.datasets+"/"+r.expected_datasets:"—";
        td.title=label(c)+" · "+(e?e.title:caption(k))+(r?.status==="partial"?" · incomplete coverage, unranked":" · not measured");
        continue;
      }
      const p=e?null:shades.get(k)?.get(c);
      const open=()=>e?(e.group==="a3"?(scoreView("geometry"),navigate("comparison")):showBreakdown(c,k)):
        matrixKeys.includes(k)?openMatrix(k,c):openProfile(c);
      const b=action(td,fmt(v,digits),open,"score");
      if(!e&&(k!=="cost"||costComparable)){
        b.style.background=heat(p);
        if(p===1)b.classList.add("best");
      }
      if(e?.bar){
        const bar=html("i",undefined,b,"bar");bar.style.width=Math.max(0,Math.min(100,v))+"%";
      }
      b.title=label(c)+" · "+(e?e.title:caption(k))+" "+fmt(v,digits)+(finite(p)?" · relative rank percentile "+Math.round(100*p):"")+
        (finite(r?.ci_low)?" · "+homeLevel(k)+" interval "+fmt(r.ci_low,digits)+" to "+fmt(r.ci_high,digits):"");
      b.setAttribute("aria-label",b.title);
    }
  }
}

// -- what is in this release -----------------------------------------------------------------
function drawStudyMap(){
  const box=byId("home-map");box.replaceChildren();
  const tasks=distinct(catalogue.map(d=>d.task));
  const tile=(tone,code,title,lines,target)=>{
    const b=action(box,undefined,target,"map-tile");b.style.setProperty("--tone",tone);
    const top=html("span",undefined,b,"map-top");
    if(code)html("b",code,top);
    html("strong",title,top);
    for(const [cls,text] of lines)html("span",text,b,cls);
    return b;
  };
  const rows=catalogue.reduce((s,d)=>s+(d.rows||0),0);
  const data=tile("var(--ink)","","Datasets",[["big",integer(catalogue.length)],
    ["muted",tasks.map(t=>catalogue.filter(d=>d.task===t).length+" "+asText(t).replace(" classification","")).join(" · ")],
    ["muted",integer(rows)+" rows in total"]],()=>navigate("catalogue"));
  const bar=html("span",undefined,data,"task-bar");
  for(const t of tasks){const i=html("i",undefined,bar);i.style.flex=String(catalogue.filter(d=>d.task===t).length);i.style.background=taskColor(t);i.title=asText(t);}
  const measured=group=>observed.filter(c=>answerGroups[group].keys.some(k=>finite(MEASURES[k]?.values[c]))).length;
  if(answerGroups.a1.keys.some(k=>MEASURES[k]?.has))
    tile("var(--blue)","A1","Answer quality",[["big",measured("a1")+" models"],["muted","AUC, rank correlation and calibration against held-out labels"]],
      ()=>{scoreView("a1");navigate("comparison");});
  if(answerGroups.a2.keys.some(k=>MEASURES[k]?.has))
    tile("var(--teal)","A2","Robustness",[["big",measured("a2")+" models"],["muted","Reversed meanings, rewording, field and option order"]],
      ()=>{scoreView("a2");navigate("comparison");});
  if(hasGeometry)
    tile("var(--violet)","A3","Similarity",[["big",observed.filter(c=>finite(answerRecords.get(c)?.a3_similarity)).length+" models"],["muted","How answers relate to text-embedding geometry"]],
      ()=>{scoreView("geometry");navigate("comparison");});
  const ranked=D.leaderboard.filter(r=>finite(r.utility)).length;
  tile("var(--accent)","B","Added value",[["big",ranked?ranked+" ranked":"Comparison design"],
    ["muted","Held-out gain from adding the answers to a predictor"]],()=>navigate("leaderboard"));
}

function drawHome(){
  findingCards(byId("home-findings"));
  drawRanking();
  drawScorecard();
  drawStudyMap();
  const lede=byId("home-lede");lede.replaceChildren();
  html("h2","Leading models by measure",lede);
  html("p","Select a card to rank the models. Each dot is one model. The coloured dot marks the best value and the dashed line the median.",lede,"muted");
}
