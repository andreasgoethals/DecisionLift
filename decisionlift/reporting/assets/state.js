
// Addressable slices work offline. No external code or data is fetched to restore a view.
function savePlot(svg,name){
  const copy=svg.cloneNode(true), source=[svg,...svg.querySelectorAll("*")];
  const background=getComputedStyle(document.documentElement).getPropertyValue("--bg").trim();
  [copy,...copy.querySelectorAll("*")].forEach((item,i)=>{
    const style=getComputedStyle(source[i]);
    for(const key of ["fill","stroke","stroke-width","font-family","font-size","font-weight","paint-order"])
      item.style.setProperty(key,style.getPropertyValue(key));
    item.removeAttribute("tabindex");item.removeAttribute("role");
  });
  const rect=el("rect",{x:0,y:0,width:"100%",height:"100%",fill:background});copy.prepend(rect);
  const a=html("a",undefined,document.body);
  a.href=URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(copy)],{type:"image/svg+xml"}));
  a.download="decisionlift-"+D.snapshot.slice(0,10)+"-"+name+".svg";
  a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
for(const type of ["pareto","behaviour"]){
  const root=byId(type+"-tools");
  for(const [suffix,caption,choices] of [
    ["highlight","Highlight",[["","All models"],...observed.map(c=>[c,label(c)])]],
    ["labels","Labels",[["all","Show names"],...(type==="pareto"?[["front","Frontier only"]]:[]),["none","Points only"]]],
    ["bounds","Axes",[["tight","Fit data"],["zero","Include zero on linear axes"]]]
  ]){
    const select=html("select",undefined,root);select.id=type+"-"+suffix;select.setAttribute("aria-label",caption);
    if(type==="pareto"&&suffix==="labels")choices.unshift(choices.splice(1,1)[0]);
    choices.forEach(([key,name])=>option(select.id,key,name));select.onchange=()=>show(type);
  }
  action(root,"Reset",()=>{
    for(const el of root.querySelectorAll("select"))el.selectedIndex=0;
    const pair=type==="pareto"?[px,py]:[bx,by];
    pair.forEach(el=>{el.value=defaults.get(el);});show(type);
  });
}
byId("manual").onclick=()=>byId("guide-panel").showModal();
byId("method-id").textContent=D.suite+"  /  record set "+D.snapshot;
if(D.repository) linkOut(byId("contribute"),D.repository.replace(/\/$/,"")+"/blob/main/CONTRIBUTING.md","github.com");
const controls=id=>[...byId(id).querySelectorAll("select[id],input[id]")];
const defaults=new Map(VIEWS.flatMap(([id])=>controls(id).map(el=>[el,el.value])));
function viewFragment(id){
  const params=new URLSearchParams({release:D.snapshot.slice(0,16)});
  for(const el of controls(id))if((el.id==="axis-view" || el.value!==defaults.get(el))&&el.value.length<=160)params.set(el.id,el.value);
  if(id==="comparison"){
    if(board.key!=="name"||!board.ascending)params.set("sort",board.key+(board.ascending?".asc":".desc"));
    for(const c of pins)params.append("pin",c);
    if(!byId("extra-filters").hidden)params.set("filters","open");
  }
  if(id==="catalogue" && activeDataset)params.set("focus",activeDataset);
  return "#"+id+"?"+params;
}
function rememberView(id){
  try{history.replaceState(null,"","#"+id);}catch{/* Some embedded browsers prevent history changes. */}
}
function readView(){
  const [id,query]=location.hash.slice(1).split("?",2);
  if(id==="work" && document.querySelector("main section.on"))return;
  const name=VIEWS.some(v=>v[0]===id)?id:"comparison";
  let params=new URLSearchParams(query||"");
  const mismatch=params.has("release")&&params.get("release")!==D.snapshot.slice(0,16);
  byId("mismatch").hidden=!mismatch;
  if(mismatch)byId("mismatch").textContent="The link points to a different set of records. This page shows the current snapshot with default filters.";
  if(mismatch)params=new URLSearchParams();
  if(query){
    for(const el of controls(name)){
      const v=params.get(el.id)??defaults.get(el);
      if(v?.length<=160 && (el.tagName!=="SELECT"||[...el.options].some(o=>o.value===v&&!o.disabled)))el.value=v;
      if(el.id==="panel-study")resetArms();
      if(el.id==="panel-arm")resetMetrics();
    }
    if(name==="comparison"){
      const [k,dir]=(params.get("sort")||"name.asc").split(".");
      board.key=k==="name"||MEASURES[k]?.has||Object.hasOwn(answerNames,k)?k:"name";board.ascending=dir!=="desc";pins.clear();
      for(const pin of params.getAll("pin").slice(0,2))if(observed.includes(pin))pins.add(pin);
      setGroupVisible("filters",params.get("filters")==="open");
      expandBoard(params.get("filters")==="open"||Number(byId("coverage").selectedIndex)>0||!!byId("find").value);
    }
    if(name==="catalogue")activeDataset=params.get("focus")||"";
    if(name==="duel")differentModels(one);
    if(name==="leaderboard")showExample();
  }
  show(name);
}
byId("share").onclick=()=>{
  const id=document.querySelector("main section.on").id,fragment=viewFragment(id);
  const link=byId("link-text");
  link.value=(location.protocol==="https:"?location.origin+location.pathname:"")+fragment;
  byId("copied").textContent="";
  byId("links-panel").showModal();link.focus();link.select();
};
byId("copy-view").onclick=async()=>{
  const link=byId("link-text");link.focus();link.select();
  try{await navigator.clipboard.writeText(link.value);byId("copied").textContent="Copied.";}
  catch{byId("copied").textContent="Your browser limits clipboard access. Copy the selected address.";}
};
window.addEventListener("hashchange",readView);
let resizeTimer;
window.addEventListener("resize",()=>{
  clearTimeout(resizeTimer);
  resizeTimer=setTimeout(()=>{
    const id=document.querySelector("main section.on")?.id;
    if(["catalogue","profiles","pareto","behaviour"].includes(id))show(id);
  },140);
});
readView();
setupFilePicker();
