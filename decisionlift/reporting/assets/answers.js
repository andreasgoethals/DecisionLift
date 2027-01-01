const groups={
  A1:{name:"Signal & confidence",keys:["binary_auc","multiclass_auc","regression_rho","calibration"],question:"What can the model infer from text alone?",
    intro:"We withhold the other columns and compare answers with known outcomes. These checks describe the features. The tabular predictor still makes the final prediction."},
  A2:{name:"Sensitivity",keys:["validity","stability","field_order","option_order"],question:"What changes an answer?",
    intro:"A model should react when the meanings of the options change and stay consistent when only the presentation changes. These are separate tests."},
  A3:{name:"Text vs answer distances",keys:["a3_similarity"],question:"Do similar texts get similar answers?",
    intro:"Two descriptions can use similar words yet point to different outcomes. We ask whether a model groups texts in the same way as a general text encoder."}
};
const geometry=(D.answer_reporting?.geometry||[]).flatMap(name=>{
  const matches=panels.filter(p=>p.evaluation==="A3"&&p.metric==="spearman"&&
    p.variant==null&&p.arm==="geometry/"+name);
  return matches.length===1?matches:[];
});
function comparisonRows(roster,axis,observations){
  return roster.flatMap(id=>{
    const row=observations.find(r=>r.component===id&&r.axis===axis);
    if(!row||(!Number.isFinite(row.value)&&!Number.isFinite(row.observed_value)&&row.status!=="partial"))return [];
    return [{id,value:row.value,observed:row.observed_value,n:row.datasets,total:row.expected_datasets,ci:[row.ci_low,row.ci_high]}];
  });
}
function measureRows(k,dataset,relative){
  if(k==="a3_similarity")return models.map(id=>{
    const byEncoder=geometry.map(p=>new Map(p.cells.filter(([c,d,v])=>
      c===id&&(!dataset||d===dataset)&&finite(v)).map(([,d,v])=>[d,v])));
    const total=dataset?1:D.dataset_count;
    const complete=byEncoder.length>0&&byEncoder.length===D.answer_reporting.geometry.length;
    const n=complete?[...byEncoder[0].keys()].filter(d=>byEncoder.every(m=>m.has(d))).length:0;
    const numbers=byEncoder.map(m=>m.size===total?mean([...m.values()]):null);
    const value=n===total?(dataset?mean(numbers):val(id,k)):null;
    return {id,value,n,total,numbers};
  });
  if(dataset){
    return models.flatMap(id=>{
      const r=D.site_per_dataset.find(x=>x.component===id&&x.measure===k&&x.dataset===dataset);
      const q=k==="validity"&&D.a2_checks.find(a=>a.component===id&&a.dataset===dataset);
      if(!r&&!(q?.measured>0))return [];
      return [{id,value:relative?r?.relative_100:r?.value,n:q?q.informative_requests:1,total:q?q.measured:1}];
    });
  }
  return comparisonRows(models,k,D.behaviour).map(r=>relative?
    {...r,value:scoreByModel.get(r.id)?.["relative_"+k],ci:[]}:r);
}
function answers(){
  const tabs=Object.keys(groups).filter(g=>groups[g].keys.some(k=>scoreKeys.includes(k)||D.behaviour.some(r=>r.axis===k)));
  if(!tabs.length){html("p","No behaviour measurements in this release.",root,"note");return;}
  const phase=loadLabel("phase",tabs),g=groups[phase],a3=phase==="A3";
  const keys=g.keys.filter(k=>scoreKeys.includes(k)||D.behaviour.some(r=>r.axis===k));
  const k=loadLabel("measure",keys),relative=!a3&&state.units==="relative";
  const idList=distinct(a3?geometry.flatMap(p=>p.cells.map(c=>c[1])):
    D.site_per_dataset.filter(r=>r.measure===k).map(r=>r.dataset));
  const selected=loadLabel("data",idList,"");
  intro("Answer diagnostics",g.question,g.intro);
  segment(root,"Behaviour test",tabs.map(t=>[t,groups[t].name]),phase,
    phase=>setState({phase,measure:"",data:"",units:"",sort:"",lens:"",detail:"",asc:false}));
  if(phase==="A2"){
    const all=state.detail!=="measure"&&!selected&&!state.measure;
    const toolbar=node(root,"controls outside");
    segment(toolbar,"Robustness view",[["overview","Four tests together"],["measure","One test in detail"]],all?"overview":"measure",
      detail=>setState({detail,measure:"",data:"",sort:"",units:"",asc:false}));
    if(all){
      const combined=robustnessOverview(root,k);
      if(combined){auditRows(combined);testsExplorer(combined,phase,k,"");return;}
    }
  }
  const card=node(root,"card"),controls=node(card,"controls");
  if(!a3)choose(controls,"test","Measure",entries(keys,titleOf),k,measure=>setState({measure,data:"",sort:""}));
  selectDataset(controls,"a-data",idList,selected,data=>setState({data}));
  if(!a3&&D.answer_reporting)segment(controls,"Units",[["raw","Original"],["relative","Normalised"]],relative?"relative":"raw",units=>setState({units,sort:""}));
  if(phase==="A1"){
    for(const d of catalogue){
      if(d.interpretation_note&&idList.includes(d.id)&&(!selected||d.id===selected))
        html("p",d.interpretation_note,card,"note");
    }
  }
  if(a3)geometryView(root,selected);
  if(a3){
    root.appendChild(card);
    root.querySelector(".segment").after(controls);
    controls.classList.add("outside");
  }
  const data=measureRows(k,selected,relative);
  const low=!relative&&lower(k),rank=rankOf(data,"value",low);
  const sort=loadLabel("sort",["name","value"],a3?"name":"value");
  const asc=state.sort===sort?state.asc:sort==="name"||low;
  data.sort((a,b)=>{
    if(sort==="name")return label(a.id).localeCompare(label(b.id))*(asc?1:-1);
    if(!finite(a.value)||!finite(b.value))return Number(finite(b.value))-Number(finite(a.value));
    return (a.value-b.value)*(asc?1:-1);
  });
  const items=data.filter(r=>finite(r.value)).flatMap(r=>[r.value,...(r.ci||[])].filter(finite));
  let [lo,hi]=relative?[0,100]:items.length?extent(items):[0,1];
  if(!relative&&["validity","binary_auc","multiclass_auc","calibration"].includes(k)){
    lo=Math.max(0,lo);hi=Math.min(1,hi);
  }
  const summary=heading(card,"",titleOf(k)+(a3?"":low?" · lower is better":" · higher is better"),relative&&lower(k)?
    "Smaller raw "+(k==="calibration"?"calibration errors":"changes in answer probabilities")+" translate into higher normalised scores.":helpOf(k));
  exportRows(summary,data.map(({id,value,ci,n,total,observed})=>({model:label(id),dataset:selected||"all",measure:k,units:relative?"relative":"raw",value,
    lower:ci?.[0],upper:ci?.[1],observed:relative?undefined:observed,n,total,rank:a3?null:rank.get(id)})),phase+"-selection");
  const n=Math.max(0,...data.map(r=>r.total||r.n||0));
  html("p",relative?"Each dataset is scaled against the fixed reference models from 0 to 100. Incomplete panels stay unranked.":
    selected?(k==="validity"?"Counts are informative reversals out of all requests. A dash means no informative reversal.":dataName(selected)+" · one dataset"):
    a3?"The model average uses "+count(geometry.length,"reference encoder")+". Select a dataset to inspect one task.":
    count(n,"applicable dataset")+" · bars show "+conf(k)+" dataset bootstrap intervals. Incomplete coverage stays unranked.",card,"fine");
  const headed=(id,t,lowerFirst)=>th=>{
    const active=sort===id;th.setAttribute("aria-sort",active?(asc?"ascending":"descending"):"none");
    const b=button(th,t+(active?(asc?" ↑":" ↓"):""),()=>{
      if(active)setState({sort:id,asc:!asc});else toggleOrder(id,lowerFirst);
    },"sort");b.dataset.control="by-"+id;
  };
  const display=v=>relative?fmt(v,1):showVal(v,k);
  if(selected&&k==="validity")html("p","A rate based on a handful of informative answers can be unstable even if it is 100%. Read the denominator before comparing the ranks.",card,"note");
  if(phase==="A1"&&!relative&&!selected)behaviourLink(card,k);
  const assoc=D.matched_associations?.find(a=>a.axis===k);
  if(!selected&&assoc&&!relative){
    const summary=node(card,"bridge");
    html("b","Does this track lift?",summary);
    html("span","Spearman ρ = "+fmt(assoc.rho,2)+" across "+assoc.models+
      " models, averaging both scores on the same "+count(assoc.datasets,"dataset")+". "+
      (Math.abs(assoc.rho)<.15?"The rank association is close to zero.":lower(k)?"A negative value means models with smaller raw "+(k==="calibration"?"errors":"changes")+" tend to add more.":"A positive value means higher scores tend to go with larger gains."),summary);
    button(summary,"Compare with overall lift →",()=>goTo("ranking",{x:k,focus:state.focus}),"link");
  }
  const where=selected&&k==="validity"?"Requests":"Tasks";
  const hasInterval=!relative&&!a3&&!selected;
  table(card,[...(a3?[]:["#"]),headed("name","Decision model",true),
    display(lo)+" – "+display(hi),headed("value",a3?"Mean ρ":"Score",low),
    ...(hasInterval?[conf(k)+" interval"]:[]),...(!selected||k==="validity"?[where]:[])],data,r=>[
      ...(a3?[]:[rank.get(r.id)||"—"]),(cell,line)=>{modelButton(r.id)(cell);if(state.focus===r.id)line.classList.add("focused");},
      cell=>strip(cell,r.value,lo,hi,r.ci,a3?"var(--violet)":phase==="A2"?"var(--accent)":"var(--blue)"),
      cell=>{html("b",display(r.value),cell);if(!relative&&!finite(r.value)&&finite(r.observed))cell.title="Partial mean "+display(r.observed);},
      ...(hasInterval?[r.ci?.every(finite)?r.ci.map(display).join(" – "):"—"]:[]),
      ...(!selected||k==="validity"?[r.total?r.n+"/"+r.total:r.n]:[])],"axisRows"+(a3?" geometry":""));
  if(a3&&geometry.length){
    const block=more(card,"Compare reference encoders");
    table(block,["Decision model",...geometry.map(p=>asText(p.arm.split("/")[1]))],data,r=>[modelButton(r.id),...r.numbers.map(ordinary)]);
  }
  if(!a3&&D.answer_reporting){
    const comparison=more(card,"Scores, ranks and optional averages");
    let displayMode="raw";
    function scores(){
      comparison.querySelector(".scores")?.remove();
      const host=node(comparison,"scores");
      segment(host,"Score display",[["raw","Original"],["rank","Ranks"],["scaled","Normalised"]],displayMode,v=>{displayMode=v;scores();});
      const normal=displayMode==="scaled",cols=normal?["a1_relative","a2_relative","a1_a2_relative"]:keys;
      html("p",normal?"The optional combined score weights signal and sensitivity equally. Only complete panels enter the average. Text similarity has no preferred direction and stays separate.":"All applicable datasets, independent of the dataset filter above. A dash denotes an incomplete measure.",host);
      const ranks=cols.map(key=>rankColumn(models.map(c=>[c,val(c,key)]),lower(key)));
      table(host,["Model",...(normal?["Signal","Sensitivity","Combined"]:cols.map(titleOf))],models,c=>[modelButton(c),...cols.map((key,i)=>normal?fmt(scoreByModel.get(c)?.[key],1):
        displayMode==="rank"?ranks[i].get(c):showVal(val(c,key),key))]);
    }
    scores();
  }
  if(phase==="A2")auditRows(card);
  testsExplorer(card,phase,k,selected);
}
