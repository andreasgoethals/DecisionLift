// Dataset exploration and the audit trail behind a displayed model average.
function auditRows(box){
  const cases=D.a2_checks.filter(x=>x.archive_above_tolerance>0||x.measured>0&&x.informative_requests===0);
  if(!cases.length)return;
  const details=more(box,"Inconclusive reversals and replay differences");
  html("p","A nearly symmetric answer may be unable to reveal whether the model followed a reversal. We leave that rate blank. Replay checks compare fresh and archived answers. Interventions use a matched replay in the same run.",details);
  const rows=cases.flatMap(r=>[
    ...(r.measured>0&&r.informative_requests===0?[[r,"Informative",0,r.measured]]:[]),
    ...(r.archive_above_tolerance>0?[[r,"Above tolerance",r.archive_above_tolerance,r.archive_checked]]:[])]);
  table(details,["Model","Dataset","Check","Requests","Max difference","Tolerance"],rows,
    ([r,t,n,total])=>[modelButton(r.component),dataName(r.dataset),t,n+"/"+total,n?fmt(r.archive_max_difference,5):"—",n?fmt(r.archive_tolerance,4):"—"]);
}
function cellsOf(p,c,d){
  return p.cells.filter(([a,b])=>(!c||a===c)&&(!d||b===d)).map(([component,dataset,value])=>({component,dataset,value}));
}
function testsExplorer(box,phase,k,selected){
  const list=panels.filter(p=>p.evaluation===phase);
  if(!list.length)return;
  const details=more(box,"Explore the individual tests");
  html("p","These are the underlying measurements. Change the test and model to see the individual tasks.",details);
  const primary=D.answer_reporting?.axes?.[k],initial=list.find(p=>p.arm===primary?.arm&&p.metric===primary?.metric&&
    (!primary.feature_set||p.variant===primary.feature_set))||(phase==="A3"?geometry[0]:null)||list[0];
  const controls=node(details,"controls"),dest=node(details);
  function refresh(){
    dest.replaceChildren();
    const p=list[Number(test.value)],rows=cellsOf(p,who.value,which.value);
    const line=node(dest,"under");html("span",count(rows.length,"measurement"),line);
    exportRows(line,rows.map(r=>({evaluation:phase,metric:p.metric,arm:p.arm,variant:p.variant,...r})),"test");
    table(dest,["Dataset","Model","Value"],rows,r=>[dataName(r.dataset),modelButton(r.component),finite(r.value)?fmt(r.value,5):"Inconclusive"],"scroll");
  }
  const test=choose(controls,"test-id","Underlying test",list.map((p,i)=>[i,asText(p.metric)+" · "+asText(panelArm(p))]),list.indexOf(initial),refresh);
  const who=choose(controls,"test-model","Decision model",[["","All models"],...entries(models,label)],loadLabel("focus",models,baseOrder[0]),refresh);
  const which=choose(controls,"test-dataset","Dataset",[["","All datasets"],...entries(catalogue.map(x=>x.id),dataName)],selected,refresh);
  refresh();
}
function datasets(){
  const top=banner("Datasets & reuse","What makes these tables informative?",
    "MulTaBench selected datasets where text improves prediction and a target-aware representation outperforms a generic one. These tasks let us compare ways to use text. They cannot tell us how often text helps in other tables.");
  const links=node(top.querySelector(".mast-copy"),"atlas-links");
  button(links,"Download result tables ↓",()=>byId("downloads").click(),"link");
  if(!byId("propose").hidden)button(links,"Add a model or predictor →",()=>byId("propose").click(),"link");
  const card=node(root,"card"),f=node(card,"controls");
  const tasks=distinct(catalogue.map(d=>d.task)),task=loadLabel("task",tasks,"");
  query(f,"search-data","Name, target or text field",state.q,v=>setState({q:v,data:""}));
  choose(f,"task","Task",[["","All tasks"],...entries(tasks,taskLabel)],task,task=>setState({task,data:""}));
  const many=loadLabel("fields",["one","many"],"");
  choose(f,"fields","Text fields",[["","Any number"],["one","One"],["many","Two or more"]],many,fields=>setState({fields,data:""}));
  const order=loadLabel("sort",["rows","name","fields","columns"]);
  choose(f,"order","Order by",[["rows","Most rows"],["name","Dataset name"],["fields","Most text fields"],["columns","Most structured fields"]],order,sort=>setState({sort}));
  button(f,"Reset",()=>goTo("datasets"),"link");
  const size=d=>order==="name"?0:order==="rows"?d.rows||0:order==="fields"?d.fields?.length||0:d.structured||0;
  const matches=catalogue.filter(d=>(!task||d.task===task)&&(!many||(many==="one"?d.fields?.length===1:d.fields?.length>=2))&&
      textMatch([d.id,d.name,d.target,...(d.fields||[])],state.q)).sort((a,b)=>size(b)-size(a)||a.name.localeCompare(b.name));
  if(!matches.length){html("p","No datasets match. Try a different task or clear the search.",card,"note");return;}
  const focus=matches.find(d=>d.id===state.data)||matches[0];
  const both=node(card,"catalogue"),left=node(both),right=node(both,"datasetDetail");
  html("div",count(matches.length,"dataset")+" · "+integer(matches.reduce((n,x)=>n+(x.rows||0),0))+" rows",left,"fine");
  const max=Math.max(1,...matches.map(d=>d.rows||0));
  for(const d of matches){
    const row=button(left,undefined,()=>{
      const y=left.scrollTop;
      setState({data:d.id});
      const detail=root.querySelector(".datasetDetail");
      detail.previousElementSibling.scrollTop=y;
      if(innerWidth<=850)detail.scrollIntoView({block:"nearest"});
    },"dataset-row");
    row.dataset.control="row-"+d.id;row.setAttribute("aria-pressed",focus===d);
    html("b",d.name,row);html("small",taskLabel(d.task),row);
    const track=node(row,"track");node(track).style.width=(100*(d.rows||0)/max)+"%";
    html("span",integer(d.rows),row);
  }
  html("div",taskLabel(focus.task)+" · "+taskMetric(focus.task),right,"kicker");
  html("h2",focus.name,right);
  if(focus.interpretation_note)html("p",focus.interpretation_note,right,"note");
  const dl=html("dl",undefined,right);
  for(const [name,v] of [["Target",focus.target],["Rows",integer(focus.rows)],["Structured fields",integer(focus.structured)],["Text fields",focus.fields?.join(", ")]]){
    html("dt",name,dl);html("dd",v||"—",dl);
  }
  if(D.paired_gains.some(x=>x.dataset===focus.id))
    button(right,"See prediction gains →",()=>goTo("gains",{data:focus.id,mode:"paired"}),"solid");
  const axis=D.site_per_dataset.find(x=>x.dataset===focus.id&&groups.A1.keys.includes(x.measure));
  if(axis)button(right,"See answer diagnostics →",()=>goTo("behaviour",{data:focus.id,measure:axis.measure}),"link");
  html("h3","Source and terms",right);
  html("p",focus.terms||focus.licence||"Check the original terms before reuse.",right);
  if(focus.scope)html("p",focus.scope,right);
  for(const [name,url] of [["Source ↗",focus.source],["Terms ↗",focus.licence_source]]){
    if(url){const a=html("a",name,right);a.hidden=true;linkOut(a,url);}
  }
  html("p",focus.revision,right,"identifier");
  exportRows(left,matches,"dataset-selection");
}
