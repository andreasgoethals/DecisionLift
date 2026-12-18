const pages={findings:["Findings",findings],behaviour:["Model behaviour",answers],gains:["Prediction gains",gains],datasets:["Datasets",datasets]};
const legacy={home:"findings",summary:"findings",synthesis:"findings",pareto:"findings",catalogue:"datasets",comparison:"behaviour",
  duel:"behaviour",patterns:"behaviour",profiles:"behaviour",leaderboard:"gains",predictors:"gains"};
let page="findings",state={};
function intro(tag,title,message){
  banner(tag,title,message);
}
function display(preserve=false){
  // Keep the viewport stable even if a chart measures layout while rebuilding the page.
  root.dataset.page=page;
  const top=scrollY,oldMin=root.style.minHeight;
  if(preserve)root.style.minHeight=root.offsetHeight+"px";
  for(const entry of byId("nav").children){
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
  page=id;state=values;byId("mismatch").hidden=true;
  try{history.pushState(null,"",address());}catch{}
  display();
  if(page==="findings"&&state.section==="comparison")root.querySelector(".section-break")?.scrollIntoView();
  else window.scrollTo(0,0);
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
    for(const k of ["q","focus","peer","subset","task","fields","sort","x","phase","data","units","measure","mode","predictor","family","method","detail","encoder","lens","section"]){
      const value=values.get(k);if(value&&value.length<=180)state[k]=value;
    }
    if(values.has("asc"))state.asc=values.get("asc")==="true";
    if(id==="predictors")state.mode="paired";
  }
  display();
  if(page==="findings"&&state.section==="comparison")root.querySelector(".section-break")?.scrollIntoView();
}
for(const [id,[name]] of Object.entries(pages)){
  const b=button(byId("nav"),name,()=>goTo(id));b.dataset.page=id;
  if(id==="behaviour"||id==="gains")b.prepend(html("span",id==="behaviour"?"A":"B",null,"navMark"));
}
byId("guide").onclick=()=>byId("guide-panel").showModal();
byId("release").textContent=D.suite+"  ·  "+integer(D.records)+" records  ·  "+D.snapshot.slice(0,10);
if(D.repository)linkOut(byId("contribute"),D.repository.replace(/\/$/,"")+"/blob/main/CONTRIBUTING.md","github.com");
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
