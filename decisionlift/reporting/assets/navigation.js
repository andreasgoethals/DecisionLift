const pages={
  findings:["Findings",findings,"What do we learn across the benchmark?"],
  gains:["Prediction gains",gains,"B · Changes by predictor, text representation and field"],
  behaviour:["Answer diagnostics",answers,"A · Signal, sensitivity and text similarity"],
  ranking:["Leaderboard",ranking,"Compare overall lift with behaviour and extraction time"],
  compare:["Head to head",comparePage,"Compare two models on the same tasks"],
  frontier:["Efficiency frontier",frontier,"Which models fit a time or cost budget?"],
  datasets:["Datasets & reuse",datasets,"Inspect tasks, download results and contribute"]
};
// Seven permalinks, five destinations. A model comparison and a cost curve
// keep their own URLs rather than sharing a second, ambiguous "mode" field.
const modelViews=["ranking","frontier","compare"];
const primaryPage=id=>modelViews.includes(id)?"ranking":id;
const legacy={models:"ranking",overview:"findings",home:"findings",summary:"findings",synthesis:"findings",pareto:"frontier",catalogue:"datasets",comparison:"compare",
  duel:"compare",patterns:"behaviour",profiles:"behaviour",leaderboard:"ranking",predictors:"gains"};
let page="findings",state={};
function intro(tag,title,message){
  banner(tag,title,message);
}
function modelTabs(){
  const tabs=node(root,"model-tabs");
  segment(tabs,"Model comparison",entries(modelViews,k=>pages[k][0]),page,id=>{
    const carry={};
    for(const k of ["focus","peer"])if(models.includes(state[k]))carry[k]=state[k];
    if(page==="ranking"&&id==="frontier"&&tuningKeys.includes(state.mode))carry.measure=state.mode;
    if(page==="frontier"&&id==="ranking"&&tuningKeys.includes(state.measure))carry.mode=state.measure;
    goTo(id,carry);
  });
}
// The first study includes analyses that require private prediction exports.
// Link to the rendered analyses without importing those exports into a Space.
function readingPath(){
  if(!D.repository||D.suite!=="decisionlift-v1")return;
  const book={
    overview:["general/5_framework_results","Prediction gains, answer behaviour and extraction costs"],
    study:["general/4_synthesis","Study design, evidence and statistical comparisons"],
    inputs:["general/1_data_and_questions","Datasets, questions and answer options"],
    activation:["general/2_feature_creation","Request counts, feature sizes and extraction time"],
    behaviours:["A/A_synthesis","How decision models respond to the same text"],
    gains:["B/B_synthesis","How the different text inputs compare"],
    A1:["A/A1","Do answers distinguish outcomes?"],
    A2:["A/A2","Do stable answers follow the intended meaning?"],
    A3:["A/A3","What changes when probabilities represent the text?"],
    B1:["B/B1","Joint and separate questions by predictor"],
    B2:["B/B2","What changes beyond a frozen embedding?"],
    B3:["B/B3","What changes after fine-tuning?"],
    B4:["B/B4","Systems that read text directly"],
    B5:["B/B5","How many labels achieve the same score?"],
    B6:["B/B6","Can we choose fields and rows before spending calls?"]
  };
  let links;
  if(page==="gains"){
    if(state.mode==="columns")links=["B6","B1"];
    else if(state.mode==="budget")links=["B5","B3"];
    else if(["averages","context"].includes(state.mode))links=["gains","B4"];
    else links=["B1","B2","B3"];
  }else if(page==="behaviour")links=["behaviours",loadLabel("phase",["A1","A2","A3"])];
  else if(page==="datasets")links=["inputs","activation"];
  else if(page==="findings")links=["overview","study","B6"];
  else links=["overview","activation"];
  const group=node(root,"study-links");
  html("h2","Continue in the study notebooks",group);
  const items=node(group,"study-paths");
  for(const key of links){
    const [path,title]=book[key];
    const anchor=html("a",undefined,items);
    anchor.hidden=true;
    linkOut(anchor,D.repository.replace(/\/$/,"")+"/blob/main/notebooks/"+path+".ipynb","github.com");
    html("b",/^[AB]\d$/.test(key)?key:path.split("/")[0]==="general"?"Study":path[0],anchor);
    html("span",title,anchor);
    html("i","↗",anchor).setAttribute("aria-hidden","true");
  }
  if(!items.querySelector("a[href]"))group.remove();
}
function display(preserve=false){
  // Keep the viewport stable even if a chart measures layout while rebuilding the page.
  root.dataset.page=page;
  const top=scrollY,oldMin=root.style.minHeight;
  if(preserve)root.style.minHeight=root.offsetHeight+"px";
  byId("current").textContent=pages[page][0];
  for(const entry of byId("sections").children){
    if(entry.dataset.page===primaryPage(page))entry.setAttribute("aria-current","page");
    else entry.removeAttribute("aria-current");
  }
  const active=document.activeElement,field=active.id,control=active.dataset?.control;
  const position=active.type==="search"?active.selectionStart:null;
  root.replaceChildren();
  try{
    if(modelViews.includes(page))modelTabs();
    pages[page][1]();
    readingPath();
  }finally{root.style.minHeight=oldMin;}
  const next=field?byId(field):control?[...root.querySelectorAll("[data-control]")].find(b=>b.dataset.control===control):null;
  if(next){
    next.focus({preventScroll:true});
    if(position!==null&&next.type==="search")next.setSelectionRange(position,position);
  }
  if(preserve)window.scrollTo({top,behavior:"instant"});
  document.title=pages[page][0]+" · DecisionLift";
}
function address(){
  const url=new URLSearchParams({release:D.snapshot.slice(0,16)});
  for(const [k,v] of Object.entries(state))if(v!==""&&v!=null)url.set(k,v);
  return "#"+page+"?"+url;
}
function setState(values){
  state={...state,...values};
  try{history.replaceState(null,"",address());}catch{}
  display(true);
}
function goTo(id,values={}){
  page=id==="findings"&&values.section==="comparison"?"ranking":id;state=values;byId("mismatch").hidden=true;
  try{history.pushState(null,"",address());}catch{}
  closeMenu();
  display();
  byId("work").focus({preventScroll:true});
  window.scrollTo(0,0);
}
function readUrl(){
  const [id,query]=location.hash.slice(1).split("?",2);
  if(id==="work")return;
  page=Object.hasOwn(pages,id)?id:Object.hasOwn(legacy,id)?legacy[id]:"findings";
  const values=new URLSearchParams(query),release=values.get("release");
  const changed=release&&release!==D.snapshot.slice(0,16);
  const mismatch=byId("mismatch");
  mismatch.hidden=!changed;
  mismatch.textContent="The link used a different snapshot. Showing current results with the default filters.";
  state={};
  if(!changed){
    for(const k of ["q","focus","peer","subset","task","fields","sort","x","phase","data","units","measure","mode","predictor","family","method","detail","encoder","lens","section","view","marks","scale","rate","zoom","linkpred","linkdata","insight","over","outcome","fieldset","spending","curve","stat","budgetdata","budgetmodel","budgetpredictor","budgetencoder","aggregate","linkfamily","training"]){
      const value=values.get(k);if(value&&value.length<=180)state[k]=value;
    }
    if(values.has("asc"))state.asc=values.get("asc")==="true";
    if(id==="predictors")state.mode="paired";
  }
  if(page==="findings"&&state.section==="comparison")page="ranking";
  closeMenu();
  display();
}
const browse=byId("browse");
function closeMenu(){
  if(browse.getAttribute("aria-expanded")!=="true")return;
  browse.setAttribute("aria-expanded","false");
  if(byId("nav").contains(document.activeElement))browse.focus({preventScroll:true});
}
browse.onclick=()=>browse.setAttribute("aria-expanded",browse.getAttribute("aria-expanded")!=="true");
byId("nav").addEventListener("keydown",event=>{if(event.key==="Escape")closeMenu();});
document.addEventListener("click",event=>{if(!byId("nav").contains(event.target))closeMenu();});
for(const [id,[name,,description]] of Object.entries(pages)){
  if(primaryPage(id)!==id)continue;
  const b=button(byId("sections"),undefined,()=>goTo(id));
  b.dataset.page=id;
  b.title=id==="ranking"?"Leaderboard, efficiency frontier and head to head":description;
  if(id==="behaviour"||id==="gains")html("b",id==="behaviour"?"A":"B",b);
  html("span",id==="ranking"?"Models & cost":name,b);
  html("small",b.title,b);
}
byId("version").textContent="v"+D.suite_version;
byId("how").onclick=byId("guide").onclick=()=>byId("guide-panel").showModal();
byId("release").textContent=D.suite+"  ·  "+integer(D.records)+" records  ·  "+D.snapshot.slice(0,10);
if(D.repository){
  const repo=D.repository.replace(/\/$/,"");
  linkOut(byId("footer-repo"),repo,"github.com");
  linkOut(byId("contribute"),repo+"/blob/main/CONTRIBUTING.md","github.com");
  linkOut(byId("model-issue"),repo+"/issues/new?template=decision_model.yml","github.com");
  linkOut(byId("predictor-issue"),repo+"/issues/new?template=predictor.yml","github.com");
  linkOut(byId("workflow"),repo+"/blob/main/CONTRIBUTING.md","github.com");
  if(!byId("workflow").hidden){
    byId("propose").hidden=false;
    byId("propose").onclick=()=>byId("contribution-panel").showModal();
  }
}
byId("share").onclick=async()=>{
  const text=location.href.split("#")[0]+address();
  try{
    await navigator.clipboard.writeText(text);
    byId("share").textContent="Link copied";setTimeout(()=>byId("share").textContent="Copy view link",2000);
  }catch{
    byId("url").value=text;byId("link-panel").showModal();byId("url").select();
  }
};
let prevWidth=innerWidth,resizeTimer;
window.addEventListener("resize",()=>{
  if(prevWidth===innerWidth)return;
  prevWidth=innerWidth;clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>{if(page!=="datasets")display(true);},150);
});
window.addEventListener("hashchange",readUrl);
readUrl();
