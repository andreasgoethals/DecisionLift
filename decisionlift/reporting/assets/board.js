// The same table supports original units, fixed-reference scores and column ranks.
const board = {key:"name", ascending:true};
const byId = id => document.getElementById(id);
function rankColumn(entries,lower) {
  // Standard competition ranks (1, 2, 2, 4) using unrounded values, before filtering.
  const sorted=entries.filter(([,v])=>Number.isFinite(v)).sort((a,b)=>(a[1]-b[1])*(lower?1:-1));
  const places=new Map();
  let place=0;
  sorted.forEach(([id,value],i)=>{
    if(!i||value!==sorted[i-1][1])place=i+1;
    places.set(id,place);
  });
  return places;
}
function toggleOrder(key,lower) {
  board.ascending=board.key===key?!board.ascending:lower;
  board.key=key;
  drawComparison();
  byId("comparison-body").querySelector("th:not([aria-sort=none])[aria-sort] button")?.focus({preventScroll:true});
}
function sortModels(rows,cols) {
  const selector=byId("answer-sort"), items=[{key:"name",title:"Model",lower:true},...cols];
  if(!items.some(x=>x.key===board.key)){board.key="name";board.ascending=true;}
  selector.replaceChildren();
  for(const item of items)for(const asc of [item.lower,!item.lower])
    option("answer-sort",item.key+(asc?".asc":".desc"),item.title+(asc?" ↑":" ↓"));
  selector.value=board.key+(board.ascending?".asc":".desc");
  const sortCol=cols.find(d=>d.key===board.key);
  rows.sort((a,b)=>{
    const x=sortCol?.cell(a),y=sortCol?.cell(b);
    const alpha=label(a).localeCompare(label(b));
    if(sortCol && (!finite(x)||!finite(y)))return Number(finite(y))-Number(finite(x))||alpha;
    return (board.ascending?1:-1)*(sortCol?x-y:alpha)||alpha;
  });
}
function drawComparison(){
  const target=byId("comparison-body");
  target.replaceChildren();
  const query=byId("find").value.toLowerCase().trim(), filter=byId("coverage").value;
  const eligible=byId("model-access").value;
  const all=COMPONENTS.filter(c=>Object.keys(MEASURES).some(k=>k!=="utility"&&
    (finite(MEASURES[k].values[c])||finite(axes.get(c+"|"+k)?.observed_value)))||finite(answerRecords.get(c)?.a3_similarity));
  const selected=all.filter(c=>(label(c)+" "+c+" "+board.search(c)).toLowerCase().includes(query)&&
    (filter==="all"||(filter==="utility"?finite(MEASURES.utility.values[c]):axes.get(c+"|validity")?.status===filter))&&
    (!eligible||modelIndex.get(c)?.access===eligible)&&board.refine(c));
  if(answerView.value==="normalised"){scores.value="normalised";answerView.value="summary";}
  if(!hasProfile)scores.value="raw";
  if(!answerView.value||answerView.value==="summary"&&!useScale()||answerView.value==="geometry"&&!hasGeometry)answerView.value="overview";
  const cols=answerColumns(all);
  sortModels(selected,cols);
  byId("match-count").textContent=selected.length+" of "+all.length+(all.length===1?" model":" models");
  board.rows=selected.map(c=>{
    const row=board.record(c,answerRecords.get(c));
    row.view=byId("axis-view").value;
    row.display_scale=isTable()?byId("score-scale").value:"raw";
    if(isTable()&&useRanks())for(const col of cols)if(col.ranked)row["rank_"+col.source]=col.cell(c)??null;
    return row;
  });
  board.onResults(selected);
  byId("selection").disabled=!selected.length;
  if(target.hidden)return;
  if(!selected.length){note(target,"No models match these filters. Reset the filters to see all models.");return;}
  const table=html("table",undefined,target);
  table.classList.toggle("narrow-table",cols.length<=6);
  table.setAttribute("aria-label","Decision model comparison");
  const head=html("thead",undefined,table);
  const groups=html("tr",undefined,head,"group-head"),fields=html("tr",undefined,head);
  function sortable(parent,key,title,lower,group,guide) {
    const th=html("th",undefined,parent),btn=action(th,undefined,()=>toggleOrder(key,lower));
    th.dataset.key=key;th.dataset.group=group;th.scope="col";
    th.setAttribute("aria-sort",board.key===key?(board.ascending?"ascending":"descending"):"none");
    const line=html("span",title,btn);
    if(board.key===key)html("i",board.ascending?" ▲":" ▼",line);
    if(guide)html("small",guide,btn);
    return th;
  }
  sortable(groups,"name","Decision model",true,"model","Pick two to compare").rowSpan=2;
  for(const group of new Set(cols.map(col=>col.group))){
    const th=html("th",undefined,groups);
    th.scope="colgroup";th.colSpan=cols.filter(c=>c.group===group).length;th.dataset.group=group;
    const g=answerGroups[group];
    if(g.view)action(th,g.title,()=>scoreView(g.view)).title="Explore "+g.title;
    else th.textContent=g.title;
  }
  for(const col of cols){
    const th=sortable(fields,col.key,col.title,col.lower,col.group,col.sub);
    th.querySelector("button").title=col.info+" Click to sort.";
  }
  const body=html("tbody",undefined,table);
  for(const c of selected){
    const tr=html("tr",undefined,body),name=html("td",undefined,tr);
    name.dataset.key="name";board.checkbox(name,c);
    const link=action(name,undefined,()=>openProfile(c),"link");
    html("span",undefined,link,"swatch").style.background=color(c);
    link.append(document.createTextNode(label(c)));link.title=fullLabel(c)+" · open profile";
    for(const col of cols)drawAnswerCell(html("td",undefined,tr),col,c);
  }
  pinBar();
}
byId("find").addEventListener("input",drawComparison);
byId("coverage").addEventListener("change",drawComparison);
byId("answer-sort").onchange=e=>{
  const [key,direction]=e.target.value.split(".");
  board.key=key;board.ascending=direction==="asc";drawComparison();
};
