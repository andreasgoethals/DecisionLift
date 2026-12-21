const pages={
  findings:["Findings",findings,"What do we learn across the benchmark?"],
  behaviour:["Model behaviour",answers,"A · Quality, confidence, robustness and similarity"],
  gains:["Prediction gains",gains,"B · Changes by predictor, text representation and field"],
  ranking:["Leaderboard",ranking,"Compare overall lift with behaviour and extraction time"],
  compare:["Head to head",comparePage,"Compare two models on the same tasks"],
  frontier:["Efficiency frontier",frontier,"Which models fit a time or cost budget?"],
  datasets:["Datasets",datasets,"Explore targets, text fields and dataset sizes"]
};
const legacy={home:"findings",summary:"findings",synthesis:"findings",pareto:"frontier",catalogue:"datasets",comparison:"compare",
  duel:"compare",patterns:"behaviour",profiles:"behaviour",leaderboard:"ranking",predictors:"gains"};
let page="findings",state={};
function intro(tag,title,message){
  banner(tag,title,message);
}
function display(preserve=false){
  // Keep the viewport stable even if a chart measures layout while rebuilding the page.
  root.dataset.page=page;
  const top=scrollY,oldMin=root.style.minHeight;
  if(preserve)root.style.minHeight=root.offsetHeight+"px";
  byId("current").textContent=pages[page][0];
  for(const entry of byId("sections").children){
    if(entry.dataset.page===page)entry.setAttribute("aria-current","page");
    else entry.removeAttribute("aria-current");
  }
  const active=document.activeElement,field=active.id,control=active.dataset?.control;
  const position=active.type==="search"?active.selectionStart:null;
  root.replaceChildren();
  try{pages[page][1]();}finally{root.style.minHeight=oldMin;}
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
    for(const k of ["q","focus","peer","subset","task","fields","sort","x","phase","data","units","measure","mode","predictor","family","method","detail","encoder","lens","section","view","marks","scale","rate","zoom","linkpred","linkdata","insight","over","outcome","fieldset","spending","curve","stat","budgetdata","budgetmodel","budgetpredictor","budgetencoder"]){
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
  const b=button(byId("sections"),undefined,()=>goTo(id));
  b.dataset.page=id;b.title=description;
  if(id==="behaviour"||id==="gains")html("b",id==="behaviour"?"A":"B",b);
  html("span",name,b);
  html("small",description,b);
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
