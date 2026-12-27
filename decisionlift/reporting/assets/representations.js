// Match every method to the same tasks before averaging. A missing result stays missing.
const embeddingName=k=>({e5_small_v2:"E5-small",e5_large_v2:"E5-large",qwen3_embedding_0_6b:"Qwen3 0.6B",e5_small_v2_tar:"Fine-tuned E5-small"})[k]||asText(k);
function preferredBaseline(data,sets,candidates){
  const rank=new Map(candidates.map(id=>[id,0]));
  if(!sets.length)return candidates[0];
  const base=data.filter(r=>r.arm==="non_text");
  for(const d of sets){
    const row=base.filter(r=>r.dataset===d&&candidates.includes(r.predictor)&&finite(r.value));
    if(row.length!==candidates.length||new Set(row.map(r=>r.predictor)).size!==row.length)return candidates[0];
    for(const a of row)rank.set(a.predictor,rank.get(a.predictor)+row.filter(b=>b.value>a.value).length+
      (row.filter(b=>b.value===a.value).length-1)/2);
  }
  return [...candidates].sort((a,b)=>rank.get(a)-rank.get(b))[0];
}
function inputRows(data,sets,predictor,model,method,extended){
  const setsById=new Map(sets.map(d=>[d.id,d.task]));
  const rows=new Map();
  for(const r of data){
    if(!setsById.has(r.dataset)||!finite(r.value)||(r.status&&r.status!=="ok"))continue;
    const metric={binary_classification:"roc_auc",multiclass_classification:"roc_auc_ovr_macro",regression:"r2"}[setsById.get(r.dataset)];
    if(metric!==r.metric)continue;
    const native=r.evaluation==="B4"&&r.kind==="native";
    if(!native&&r.predictor!==predictor)continue;
    if(r.kind==="decision"&&r.component!==model)continue;
    const k=r.arm,v=r.variant||"",isPer=v==="per_column/32";
    let name,group,order;
    if(k==="non_text") [name,group,order]=["Baseline","base",0];
    else if(k==="structured_only"&&extended) [name,group,order]=["Structured columns only","base",-1];
    else if(k==="non_text_plus_both") [name,group,order]=["Decision features","answer",10];
    else if(k==="non_text_plus_frozen_e5"&&(isPer||extended&&v==="joint/64")&&(extended||r.component===method)){
      [name,group,order]=[embeddingName(r.component)+(isPer?"":" · joint"),"frozen",isPer?20:22];
    }else if(k==="non_text_plus_tar"&&(isPer||extended&&v==="joint/64")){
      [name,group,order]=[embeddingName(r.component)+(isPer?"":" · joint"),"adapted",isPer?30:31];
    }else if(k==="non_text_plus_both_plus_frozen_e5"&&v==="encoder-e5_small_v2+per_column/32")
      [name,group,order]=["E5-small + decisions","stack",40];
    else if(k==="non_text_plus_tar_plus_both"&&v==="encoder-e5_small_v2_tar+per_column/32")
      [name,group,order]=["Fine-tuned E5-small + decisions","stack",41];
    else if(native&&k==="original_features"&&r.component===r.predictor&&!v)[name,group,order]=[learner(r.component),"native",50];
    else continue;
    const id=JSON.stringify([r.evaluation,k,v,r.component]);
    if(!rows.has(id))rows.set(id,{name,group,order,arm:k,variant:v,component:r.component,predictor:r.predictor,values:new Map()});
    const rec=rows.get(id);
    if(rec.values.has(r.dataset))rec.invalid=true;
    rec.values.set(r.dataset,r.value);
  }
  return [...rows.values()].map(({values,invalid,...r})=>({...r,tasks:values.size,
    byTask:invalid?new Map():values,score:invalid?null:mean(sets.map(d=>values.get(d.id)))}))
    .sort((a,b)=>a.order-b.order||a.name.localeCompare(b.name));
}
// A B4 pair keeps the native text predictor fixed. Never substitute the Group B tabular predictor.
function nativePairs(data,sets,model){
  const tasks=new Map(sets.map(d=>[d.id,d.task]));
  const k={binary_classification:"roc_auc",multiclass_classification:"roc_auc_ovr_macro",regression:"r2"};
  const rows=data.filter(r=>r.evaluation==="B4"&&tasks.has(r.dataset)&&k[tasks.get(r.dataset)]===r.metric&&
    (!r.status||r.status==="ok")&&finite(r.value)&&!r.variant);
  const base=rows.filter(r=>r.arm==="original_features"&&r.kind==="native"&&r.component===r.predictor);
  const more=rows.filter(r=>r.arm==="original_features_plus_both"&&r.kind==="decision"&&r.component===model);
  const out=[];
  for(const predictor of new Set(base.map(r=>r.predictor))){
    const get=(list,id)=>{
      const matches=list.filter(r=>r.dataset===id&&r.predictor===predictor);
      return matches.length===1?matches[0].value:null;
    };
    const seen=sets.map(({id})=>[get(base,id),get(more,id)]);
    const before=mean(seen.map(([a])=>a)),after=finite(before)?mean(seen.map(([,b])=>b)):null;
    out.push({predictor,model,before,after,change:finite(after)?after-before:null,
      matched:seen.filter(pair=>pair.every(finite)).length,datasets:sets.length});
  }
  return out;
}
function incrementalGains(rows,sets){
  // The benchmark stacks decision features only with the per-field E5-small encoders.
  const comparisons=[];
  for(const [caption,encoder,arm] of [
    ["Frozen E5-small","e5_small_v2","non_text_plus_both_plus_frozen_e5"],
    ["Fine-tuned E5-small","e5_small_v2_tar","non_text_plus_tar_plus_both"]]){
    const before=rows.find(r=>r.component===encoder&&r.variant==="per_column/32");
    const after=rows.find(r=>r.arm===arm);
    if(!before||!after)continue;
    const points=sets.map(({id})=>{
      const a=before.byTask.get(id),b=after.byTask.get(id);
      return {id,a,b,gain:finite(a)&&finite(b)?b-a:null};
    });
    comparisons.push({caption,encoder,points,avg:mean(points.map(r=>r.gain))});
  }
  return comparisons;
}
function incrementalPlot(box,rows,sets,unit,predictor,model){
  const pairs=incrementalGains(rows,sets);
  if(!pairs.length)return;
  const span=Math.max(.0001,...pairs.flatMap(g=>g.points.map(r=>Math.abs(r.gain||0))));
  const part=node(box,"incremental");
  const headingRow=node(part,"recipe-context");
  html("h3","What does "+label(model)+" add when the predictor already has embeddings?",headingRow);
  exportRows(headingRow,pairs.flatMap(g=>g.points.map(r=>({predictor,model,encoder:g.encoder,dataset:r.id,
    metric:unit,embedding_score:r.a,combined_score:r.b,change:r.gain}))),"additional-gain");
  const panes=node(part,"extra-panes");
  const readout=html("p","",part,"fine");
  const hint="Bars show the change on each dataset in the same order and scale. Up means a gain. Highlight a bar for its scores or select it to inspect the task.";
  readout.textContent=hint;
  for(const g of pairs){
    const panel=node(panes,"extra-wrap");
    const pane=node(panel,"extra-panel");
    const copy=node(pane);
    html("b",g.caption,copy);
    html("strong",delta(g.avg,4)+" "+unit,copy,finite(g.avg)&&g.avg<0?"loss":"gain");
    html("small","Mean change",copy);
    const chart=node(pane,"extra-bars");
    for(const r of g.points){
      const b=button(chart,undefined,()=>setState({mode:"context",focus:model,predictor,data:r.id}));
      if(!finite(r.gain)){b.disabled=true;b.textContent="—";continue;}
      const text=dataName(r.id)+"  ·  "+g.caption+" "+ordinary(r.a)+" → "+ordinary(r.b)+" with decisions ("+delta(r.gain,4)+" "+unit+")";
      b.setAttribute("aria-label",text);
      b.dataset.control="increment-"+g.encoder+"-"+r.id;
      const bar=html("i",undefined,b,r.gain<0?"decrease":"");
      bar.style.height=44*Math.abs(r.gain)/span+"%";
      b.onmouseenter=b.onfocus=()=>{readout.textContent=text;};
      b.onmouseleave=b.onblur=()=>{readout.textContent=hint;};
    }
    const peak=g.points.filter(r=>finite(r.gain)).sort((a,b)=>Math.abs(b.gain)-Math.abs(a.gain))[0];
    if(peak){
      const note=node(panel,"most-change");
      html("span","Largest change",note);
      button(note,dataName(peak.id)+" ("+delta(peak.gain,4)+")",
        ()=>setState({mode:"context",focus:model,predictor,data:peak.id}),"link");
    }
  }
}
function compareAddedValue(box,rows,data,selected,p,id,other,method,unit){
  const comparison=inputRows(data,selected,p,other,method,false);
  const pairs=node(box,"paired-inputs");
  // For both stacks the reference stays E5-small even when a different generic encoder is displayed.
  const refs=inputRows(data,selected,p,id,"e5_small_v2",false);
  const ref=arm=>refs.find(r=>r.arm===arm)?.score;
  const gain=(v,base)=>finite(v)&&finite(base)?delta(v-base,4):"—";
  const line=(left,a,b,cls)=>{
    const row=node(pairs,cls);
    html("span",left,row);html("b",a,row,"one");html("b",b,row,"two");
  };
  line("Added "+unit,label(id),label(other),"pair-title");
  for(const [text,arm,reference] of [["Over structured","non_text_plus_both","non_text"],
      ["Over generic E5-small","non_text_plus_both_plus_frozen_e5","non_text_plus_frozen_e5"],
      ["Over fine-tuned E5-small","non_text_plus_tar_plus_both","non_text_plus_tar"]]){
    const base=ref(reference);
    line(text,...[rows,comparison].map(all=>gain(all.find(r=>r.arm===arm)?.score,base)),"pair-effect");
  }
  for(const row of rows.filter(r=>r.group==="answer"||r.group==="stack")){
    const twin=comparison.find(r=>r.arm===row.arm);
    row.name=row.name.replace(/Decision features|decisions/,()=>label(id));
    if(twin)rows.splice(rows.indexOf(row)+1,0,{...twin,name:twin.name.replace(/Decision features|decisions/,()=>label(other)),peer:true});
  }
}
function nativeResults(box,data,sets,ids,unit){
  const pairs=ids.flatMap(id=>nativePairs(data,sets,id));
  if(!pairs.some(p=>finite(p.change)))return;
  const header=heading(box,"B4   /   Matched native predictors","Do the answers help systems that already read the text?",
    "Each row holds the entire text-aware predictor fixed. A change requires both scores on every selected dataset.");
  table(box,["Text-aware predictor","Decision model","Without answers","With answers","Δ "+unit,"Tasks"],pairs,r=>[
    learner(r.predictor),label(r.model),ordinary(r.before),ordinary(r.after),delta(r.change,4),r.matched+"/"+r.datasets]);
  exportRows(header,pairs.map(r=>({...r,metric:unit})),"native-gains");
}
function inputComparison(box,compact,focus,peer){
  const data=D.context_scores||[];
  const pids=preds.filter(p=>data.some(r=>r.arm==="non_text"&&r.predictor===p));
  const names=baseOrder.filter(id=>data.some(r=>r.arm==="non_text_plus_both"&&r.component===id));
  if(!pids.length||!names.length){html("p","No matched input comparisons for this release.",box);return;}
  const standard=preferredBaseline(data,catalogue.map(d=>d.id),pids);
  const p=loadLabel("predictor",pids,standard),id=names.includes(focus)?focus:names[0];
  const families=[["classification","Classification"],["regression","Regression"]].filter(([k])=>catalogue.some(d=>(d.task==="regression")===(k==="regression")));
  const family=loadLabel("family",families.map(([k])=>k));
  const selected=catalogue.filter(d=>(d.task==="regression")===(family==="regression"));
  const unit=family==="regression"?"R²":"AUC";
  const title=heading(box,compact?"Group B   /   Prediction gains":"Average held-out scores",
    compact?"Which model adds more to this predictor?":"Which text inputs help the same predictor?",
    compact?null:"Compare decision features, generic embeddings and embeddings fine-tuned with training labels. Add the answers to each representation on the same test rows. Native systems change the entire pipeline.");
  const controls=node(box,"controls recipe");
  choose(controls,"recipe-predictor","Tabular predictor",entries(pids,learner),p,predictor=>setState({predictor}));
  if(!compact)choose(controls,"recipe-model","Decision model",entries(names,label),id,focus=>setState({focus}));
  const embs=distinct(data.filter(r=>r.arm==="non_text_plus_frozen_e5"&&r.variant==="per_column/32").map(r=>r.component));
  const method=loadLabel("method",embs,embs.includes("e5_small_v2")?"e5_small_v2":embs[0]);
  if(compact&&embs.length)choose(controls,"short-embedding","Frozen encoder alone",entries(embs,embeddingName),method,method=>setState({method}));
  segment(controls,"Average by task",families,family,family=>setState({family}));
  const rows=inputRows(data,selected,p,id,method,!compact);
  const other=compact&&peer&&peer!==id&&names.includes(peer)?peer:null;
  if(!compact)incrementalPlot(box,rows,selected,unit,p,id);
  else if(other)compareAddedValue(box,rows,data,selected,p,id,other,method,unit);
  else{
    // Keep the registered matched E5-small contrast even if the viewer swaps the frozen reference.
    const extra=incrementalGains(method==="e5_small_v2"?rows:inputRows(data,selected,p,id,"e5_small_v2",false),selected);
    if(extra.length===2&&extra.every(r=>finite(r.avg))){
      const callout=node(box,"recipe-note");
      html("span","Extra "+unit+" from "+label(id)+" answers",callout);
      for(const row of extra)html("b",delta(row.avg,4)+" over "+row.caption,callout);
    }
  }
  const base=rows.find(r=>r.arm==="non_text")?.score;
  const detail=node(box,"recipe-context");
  html("b",unit+" · "+count(selected.length,"dataset"),detail);
  html("span",other?label(id)+" and "+label(other):"Answers from "+label(id),detail);
  const finiteValues=rows.map(r=>r.score).filter(finite);
  const lo=Math.min(0,...finiteValues),hi=Math.max(1,...finiteValues);
  const position=v=>100*(v-lo)/(hi-lo)+"%";
  let native=false;
  for(const r of rows){
    if(r.group==="native"&&!native){
      native=true;
      html("div","Native text systems   /   Independent predictors",box,"separate");
    }
    const row=node(box,"recipe-row "+r.group+(r.peer?" paired-second":""));
    const text=html("span",r.name,row);text.title=r.arm+" "+r.variant;
    const strip=node(row,"answerStrip");
    if(finite(r.score)){
      const rect=node(strip);rect.style.left=position(Math.min(0,r.score));
      rect.style.width=100*Math.abs(r.score)/(hi-lo)+"%";
      if(r.score<0)rect.classList.add("negative");
    }
    if(finite(base)&&!native)html("i",undefined,strip).style.left=position(base);
    html("b",ordinary(r.score),row);
    const change=!native&&finite(base)&&finite(r.score)&&r.arm!=="non_text"?r.score-base:null;
    const extra=html("small",finite(change)?delta(change):!finite(r.score)?r.tasks+"/"+selected.length:"",row);
    if(finite(change))extra.className=change<0?"loss":"gain";
  }
  exportRows(title,rows.map(({byTask,...r})=>({...r,metric:unit,family,baseline:r.group==="native"?null:base,
    difference:finite(r.score)&&finite(base)&&r.group!=="native"?r.score-base:null})),"input-comparison");
  html("p","Equal weight per dataset. The line marks the baseline with structured inputs and text availability. Changes are absolute "+unit+" differences. Combined inputs use E5-small.",box,"fine");
  nativeResults(box,data,selected,[id,other].filter(Boolean),unit);
  if(compact){
    button(box,"Compare inputs and added value →",()=>goTo("gains",{mode:"averages",focus:id,predictor:p,family}),"link");
  }else{
    html("p","Each dataset score averages five test folds. Classification combines binary AUC and macro one-vs-rest AUC. A missing task leaves the mean blank. Per-field embeddings use 32 principal components per field, joint embeddings use 64. Adaptation uses training labels only. Decision features combine separate and joint answers.",box,"fine");
    const moreInfo=more(box,"How to interpret these comparisons");
    html("p","The default predictor has the lowest mean baseline rank when all predictors cover every dataset. On a fresh visit the decision model comes from the lift ranking. These are descriptive choices on the same benchmark. Neither selects a new winner per dataset. The whole-system scores include differences in training and architecture.",moreInfo);
    button(box,"Inspect individual tasks →",()=>setState({mode:"context",focus:id,predictor:p,data:selected[0]?.id}),"link");
  }
}

// Use one common set of eligible tasks for all paths, including the linear predictor.
function matchedRanks(pairs,ids,predictors,expected){
  if(ids.length<2||predictors.length<2)return [];
  const clean=pairs.filter(r=>ids.includes(r.component)&&predictors.includes(r.predictor)&&finite(r.gain));
  const groups=new Map();
  for(const row of clean){
    if(!groups.has(row.dataset))groups.set(row.dataset,new Map());
    const set=groups.get(row.dataset),key=JSON.stringify([row.component,row.predictor]);
    if(set.has(key))return [];
    set.set(key,row.gain);
  }
  const tasks=[...groups.values()].filter(s=>s.size===ids.length*predictors.length);
  if(!tasks.length||tasks.length!==expected)return [];
  const rows=ids.map(id=>{
    const values=predictors.map(p=>mean(tasks.map(d=>d.get(JSON.stringify([id,p])))));
    return {id,tasks:tasks.length,values};
  });
  const ranks=predictors.map((p,i)=>rankColumn(rows.map(r=>[r.id,r.values[i]]),false));
  return rows.map(r=>({...r,places:ranks.map(a=>a.get(r.id))}));
}
function rankPaths(box){
  const n=scoreByModel.get(ranked[0])?.datasets;
  const rows=matchedRanks(D.paired_gains,ranked,preds,n);
  if(!rows.length){html("p","A rank comparison requires a shared panel of measured tasks.",box,"note");return;}
  const headingRow=heading(box,"Matched tasks","Does a model keep its rank?",
    "Each line follows one decision model. All predictors use the same "+count(n,"dataset")+
    ". Rank 1 closes the largest average share of the remaining gap. The other matrix views use each predictor’s own eligible tasks.");
  const controls=node(box,"controls comparePair");
  const a=loadLabel("focus",ranked),rest=ranked.filter(id=>id!==a);
  const c=loadLabel("peer",rest,rest.at(-1));
  const pick=focus=>setState({focus,peer:focus===c?a:c});
  choose(controls,"path-model","●  Highlight",entries(ranked,label),a,pick);
  choose(controls,"path-peer","■  Compare with",entries(rest,label),c,peer=>setState({peer}));
  const chart=node(box,"path-chart");
  const width=Math.max(254,Math.floor(chart.getBoundingClientRect().width)),small=width<520;
  const height=Math.max(225,Math.min(460,rows.length*21));
  const h=height+58,start=small?42:76;
  const x=i=>start+(width-start-(small?22:65))*i/(preds.length-1);
  const y=k=>39+height*(k-1)/(rows.length-1);
  const svg=el("svg",{viewBox:[0,0,width,h].join(" "),width:"100%",role:"group","aria-label":"Decision model ranks for each tabular predictor"},chart);
  for(let k=1;k<=rows.length;k++){
    if(rows.length>22&&k>1&&k!==rows.length&&k%5)continue;
    el("line",{x1:x(0)-7,x2:x(preds.length-1)+7,y1:y(k),y2:y(k),class:"grid"},svg);
    el("text",{x:5,y:y(k)+4},svg,"#"+k);
  }
  preds.forEach((p,i)=>{
    const text=small?learner(p).split(/[ /]/)[0]:learner(p);
    el("text",{x:x(i),y:15,"text-anchor":"middle",class:"axis-label"},svg,text);
  });
  const sequence=[...rows].sort((r,s)=>Number([a,c].includes(r.id))-Number([a,c].includes(s.id)));
  for(const r of sequence){
    const special=[a,c].includes(r.id);
    const g=el("g",{class:"rank-path"+(r.id===a?" one":r.id===c?" two":""),
      tabindex:"0",role:"button","data-control":"line-"+r.id,"aria-label":label(r.id)+" ranks "+r.places.join(", ")},svg);
    el("title",{},g,label(r.id)+" · "+r.places.join(" → "));
    const points=r.places.map((k,i)=>x(i)+","+y(k)).join(" ");
    el("polyline",{points,fill:"none",stroke:"transparent","stroke-width":12},g);
    el("polyline",{points,fill:"none",stroke:"currentColor","stroke-width":special?3:1.75},g);
    r.places.forEach((k,i)=>{
      const attrs={fill:"currentColor",stroke:"var(--paper)","stroke-width":1};
      if(r.id===c)el("rect",{...attrs,x:x(i)-5,y:y(k)-5,width:10,height:10},g);
      else el("circle",{...attrs,cx:x(i),cy:y(k),r:special?5:3},g);
    });
    g.onclick=()=>pick(r.id);
    g.onkeydown=e=>{if(["Enter"," "].includes(e.key)){e.preventDefault();pick(r.id);}};
  }
  const selected=[a,c].map(id=>rows.find(r=>r.id===id));
  table(box,["Decision model",...preds.map(learner)],selected,r=>[modelButton(r.id),...r.values.map((v,i)=>"#"+r.places[i]+" · "+pct(v))],"matrix");
  exportRows(headingRow,rows.flatMap(r=>preds.map((predictor,i)=>({model:r.id,predictor,rank:r.places[i],gain:r.values[i],datasets:n}))),"matched-ranks");
  button(box,"Download chart ↓",()=>savePlot(svg,"matched-ranks"),"link");
}
