// All inputs are release metadata. Keep navigation and downloads local to the page.
const asText = s => String(s ?? "").replaceAll("_", " ");
const integer = n => Number.isFinite(n) ? n.toLocaleString("en-US") : "—";
const distinct = values => [...new Set(values.filter(Boolean))].sort();
function option(id, key, title) {
  const item = html("option", title, byId(id));
  item.value = key;
}
function linkOut(node, address, host) {
  try {
    const url = new URL(address);
    if(url.protocol !== "https:" || url.username || url.password || (host && url.hostname !== host)) return;
    node.href = url.href;
    node.target = "_blank";
    node.rel = "noopener noreferrer";
    node.hidden = false;
  } catch { /* Missing or malformed source references stay unavailable. */ }
}
function useTheme(dark) {
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  byId("theme").textContent = dark ? "☀  Light" : "◐  Dark";
  byId("theme").setAttribute("aria-pressed", String(dark));
}
let preferred = matchMedia("(prefers-color-scheme: dark)").matches;
try {
  const previous = localStorage.getItem("decisionlift.theme");
  if(previous) preferred = previous === "dark";
} catch { /* Third-party frames can disable storage. */ }
useTheme(preferred);
byId("theme").onclick = () => {
  useTheme(document.documentElement.dataset.theme !== "dark");
  try { localStorage.setItem("decisionlift.theme", document.documentElement.dataset.theme); } catch {}
};
linkOut(byId("repo"), D.repository, "github.com");
if (/^[\w.-]+\/[\w.-]+$/.test(D.hub)) linkOut(byId("hub"), "https://huggingface.co/datasets/"+D.hub+
  (/^[a-f0-9]{40}$/.test(D.dataset_revision)?"/tree/"+D.dataset_revision:""), "huggingface.co");
const tableNames = {
  all_tests:"Group A · individual model measurements", controls:"Group A · encoder controls and compute",
  leaderboard:"Model scores and coverage", behaviour:"Behaviour and uncertainty", models:"Model revisions",
  site_per_dataset:"Scores by dataset", cost:"Extraction cost", metric_intervals:"Metric intervals",
  model_differences:"Paired model differences", predictor_matrix:"Predictor matrix",
  paired_gains:"Gains by dataset", rank_agreement:"Rank agreement", datasets:"Dataset catalogue", a2_checks:"Coverage and replay audit"
};
function csvValue(v) {
  let s = v == null ? "" : typeof v === "object" ? JSON.stringify(v) : String(v);
  // Escape formulas in spreadsheet text cells. Keep negative numbers numeric.
  if(typeof v === "string" && (/^\s*[=+\-@]/.test(s) || /^[\t\r\n]/.test(s))) s = "'" + s;
  return '"' + s.replaceAll('"','""') + '"';
}
function download(name, rows, type) {
  if(!rows.length) return;
  const fields = D.columns[name] || [...new Set(rows.flatMap(r => Object.keys(r)))];
  const body = type === "json" ? JSON.stringify(rows,null,2) :
    [fields.map(csvValue).join(","), ...rows.map(r => fields.map(k => csvValue(r[k])).join(","))].join("\r\n") + "\r\n";
  const blob = new Blob([body], {type: type === "json" ? "application/json" : "text/csv;charset=utf-8"});
  const a = html("a",undefined,document.body);
  a.href = URL.createObjectURL(blob);
  a.download = "decisionlift-" + D.snapshot.slice(0,10) + "-" + name + "." + type;
  a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href),30000);
}
byId("downloads").onclick = () => byId("download-panel").showModal();
byId("selection").onclick = () => download("selection",board.rows,"csv");
for (const value of distinct(D.models.filter(r=>r.kind==="decision").map(r=>r.access))) option("model-access",value,asText(value));
for (const key of ["display-mode","model-access"]) byId(key).onchange = drawComparison;
byId("reset").onclick = () => {
  for (const id of ["coverage","model-access","display-mode","family","provider","replay","density","threshold-metric"]) byId(id).selectedIndex=0;
  for(const id of ["find","threshold-min","threshold-max"]) byId(id).value = "";
  pins.clear(); byId("axis-view").value="overview"; byId("rank-state").value="off"; byId("score-scale").value="raw";
  setGroupVisible("filters",false);
  board.key = "name"; board.ascending = true; drawComparison();
};
for (const [value,name] of [[D.dataset_count,"Datasets"],[D.behaviour.filter(r=>Number.isFinite(r.value)||Number.isFinite(r.observed_value)).reduce((set,r)=>set.add(r.component),new Set()).size,"Models measured"],[D.records,"Score records"]]) {
  const cell = html("div",undefined,byId("stats"));
  html("strong",integer(value),cell); html("span",name,cell);
}
const catalogue = D.datasets;
for (const key of distinct(catalogue.map(x=>x.task))) option("task",key,asText(key));
for (const item of catalogue) for(const key of ["dataset-focus","gain-dataset","panel-focus"]) option(key,item.id,item.name);
byId("dataset-focus").onchange = drawDatasets;
let activeDataset = "";
function drawCatalogue() {
  const search = byId("dataset-search").value.trim().toLowerCase();
  const task = byId("task").value, rights=byId("rights").value, fields=byId("fields").value, order=byId("order").value;
  const subset = catalogue.filter(d =>
    [d.name,d.id,d.target,d.terms,d.scope,...(d.fields||[])].join(" ").toLowerCase().includes(search) &&
    sizeMatch(d) && (!task || d.task===task) && (!rights || Boolean(d.licence) === (rights==="known")) &&
    (!fields || (fields==="1" ? d.fields?.length===1 : d.fields?.length>=2)));
  const size = d => order==="rows" ? d.rows||0 : order==="fields" ? d.fields?.length||0 : order==="small" ? -(d.rows||0) : order==="structured" ? d.structured||0 : 0;
  subset.sort((a,b)=>(order==="task" ? asText(a.task).localeCompare(asText(b.task)) : 0) || size(b)-size(a) || a.name.localeCompare(b.name));
  const list = byId("dataset-list"), card = byId("dataset-card");
  list.replaceChildren(); card.replaceChildren();
  byId("data-count").textContent = subset.length + " of " + catalogue.length + " datasets";
  const focus = subset.find(d=>d.id===activeDataset) || subset[0];
  drawMap(subset,focus);
  if(!subset.length) {note(list,"No datasets match this selection.");return;}
  const largest = Math.log1p(Math.max(1,...catalogue.map(d=>d.rows||0)));
  for(const d of subset) {
    const b = html("button",undefined,list,"data-row");
    b.setAttribute("aria-pressed",String(d===focus));
    b.style.setProperty("--task",taskColor(d.task));
    const col = html("span",undefined,b);
    html("b",d.name,col); html("small",asText(d.task) || d.id,col);
    const track = html("span",undefined,b,"track");
    html("i",undefined,track).style.width=(100*Math.log1p(d.rows||0)/largest)+"%";
    html("strong",integer(d.rows),b);
    b.onclick = () => {
      activeDataset=d.id; const y=list.scrollTop; drawCatalogue();
      list.scrollTop=y; list.querySelector('[aria-pressed=true]')?.focus({preventScroll:true});
    };
  }
  html("p","DATASET DETAILS",card,"eyebrow");
  html("h3",focus.name,card); html("div",focus.id,card,"identifier");
  for (const [key,v] of [["Task",asText(focus.task)],["Target",focus.target],["Rows",integer(focus.rows)],
       ["Structured fields",integer(focus.structured)],["Text fields",focus.fields?.join(", ")],["Label at collection",focus.licence || "Unverified"]]) {
    const row=html("div",undefined,card,"pair");
    html("small",key,row); html("span",v || "—",row);
  }
  html("p",focus.revision,card,"identifier");
  if(focus.terms) {
    html("p","SOURCE REVIEW" + (focus.checked ? " · " + focus.checked : ""),card,"eyebrow");
    html("strong",focus.terms,card);
    if(focus.scope) html("p",focus.scope,card);
  }
  for(const [name,url] of [["Source ↗",focus.source],["Terms ↗",focus.licence_source]]) {
    if(url) {const a=html("a",name,card); a.hidden=true;linkOut(a,url);}
  }
  const jump=html("button","Explore measurements →",card,"primary");
  jump.onclick=()=>{
    resetMatrix();byId("dataset-focus").value=focus.id;
    const first=D.site_per_dataset.find(r=>r.dataset===focus.id && Number.isFinite(r.value));
    if(first) byId("dataset-measure").value=first.measure;
    navigate("datasets");
  };
}
for(const id of ["task","rights","fields","order","scale-data","map-y"]) byId(id).onchange=drawCatalogue;
byId("dataset-search").oninput=drawCatalogue;
byId("clear-data").onclick=()=>{
  byId("dataset-search").value="";
  for(const id of ["task","rights","fields","order","scale-data","map-y"]) byId(id).selectedIndex=0;
  activeDataset="";drawCatalogue();
};
for(const [i,[heading,detail]] of [
  ["Baseline","Fit the predictor on structured features and text availability."],
  ["Add decisions","Use the same splits and predictor, adding model responses."],
  ["Pair the scores","Compare held-out predictions within each dataset."]
].entries()) {
  const item=html("article",undefined,byId("protocol"));
  html("small","0"+(i+1),item); html("b",heading,item); html("p",detail,item);
}
for (const key of distinct([...D.headline.strong_predictors,...D.paired_gains.map(r=>r.predictor)]))
  option("predictor",key,D.predictor_labels[key] || key);
// Render a single, identified panel. No averages across tasks, variants or metrics.
const panels = (D.panels || []).filter(p=>p.cells.length);
// A rate with no informative reversals has no finite metric record. Keep the
// measured denominator in view and export an explicit null, never a zero rate.
const swapPanel=panels.find(p=>p.evaluation==="A2" && p.arm==="meaning_swap" &&
  p.variant==="all_requests" && p.metric==="meaning_following_rate");
if(swapPanel) {
  const keys=new Set(swapPanel.cells.map(([m,d])=>JSON.stringify([m,d])));
  for(const r of D.a2_checks)
    if(r.measured>0 && r.informative_requests===0 && !keys.has(JSON.stringify([r.component,r.dataset])))
      swapPanel.cells.push([r.component,r.dataset,null]);
}
const panelArm = p => [p.arm,p.variant].filter(Boolean).join(" · ");
function testRecords(){
  return (D.panels||[]).flatMap(({cells,...p})=>cells.map(([component,dataset,value])=>({...p,component,dataset,value})));
}
byId("release-id").textContent = D.suite + "  /  " + D.suite_version + "  /  snapshot " + D.snapshot.slice(0,12);
if(D.dataset_revision)html("p","Dataset commit "+D.dataset_revision,byId("download-panel"),"identifier");
for(const [key,title] of Object.entries(tableNames)) {
  const rows = D[key] || [];
  const count = key==="all_tests" ? (D.panels||[]).reduce((n,p)=>n+p.cells.length,0) : rows.length;
  const row = html("div",undefined,byId("download-list"));
  html("span",title,row);
  html("small",count ? integer(count) : "No data",row);
  for (const type of ["csv","json"]) {
    const b = html("button",type.toUpperCase(),row);
    b.disabled = !count;
    b.setAttribute("aria-label", "Download " + title + " " + type);
    b.onclick = () => download(key,key==="all_tests"?testRecords():rows,type);
  }
}
for(const opt of byId("panel-study").options)
  opt.disabled = !panels.some(p=>p.evaluation===opt.value);
for(const key of distinct(catalogue.map(x=>x.task))) option("panel-task",key,asText(key));
for(const key of COMPONENTS.filter(k=>panels.some(p=>p.cells.some(c=>c[0]===k)))) option("panel-model",key,label(key));
function resetMetrics() {
  const panel=byId("panel-study").value, arm=byId("panel-arm").value;
  byId("panel-metric").replaceChildren();
  for(const p of panels.filter(r=>r.evaluation===panel && panelArm(r)===arm))
    option("panel-metric",p.metric,measureTitle(p.metric));
  const first=["classification_auc","mean_normalized_entropy","excess_tv","meaning_following_rate","spearman","ece"];
  for(const name of first)
    if([...byId("panel-metric").options].some(o=>o.value===name)) {byId("panel-metric").value=name;break;}
}
function resetArms() {
  const phase=byId("panel-study").value;
  const arms=distinct(panels.filter(p=>p.evaluation===phase).map(panelArm));
  byId("panel-arm").replaceChildren();
  for(const name of arms) option("panel-arm",name,testTitle(name));
  const initial=arms.find(n=>n==="profile · joint" || n==="stability/wording · joint");
  if(initial) byId("panel-arm").value=initial;
  resetMetrics();
}
resetArms();
byId("panel-study").onchange=()=>{resetArms();drawPatterns();};
byId("panel-arm").onchange=()=>{resetMetrics();drawPatterns();};
for(const id of ["panel-task","panel-metric","panel-model"]) byId(id).onchange=drawPatterns;
function drawPatterns() {
  const phase=byId("panel-study").value, arm=byId("panel-arm").value, metric=byId("panel-metric").value;
  const p=panels.find(x=>x.evaluation===phase && panelArm(x)===arm && x.metric===metric);
  const target=byId("panel-table"), key=byId("panel-key"), detail=byId("panel-detail");
  target.replaceChildren();key.replaceChildren();detail.replaceChildren();
  const task=byId("panel-task").value, focus=byId("panel-model").value, selected=byId("panel-focus").value;
  const names=new Map(catalogue.map(d=>[d.id,d]));
  const cells=(p?.cells||[]).filter(([m,d])=>(!task||names.get(d)?.task===task) && (!focus||m===focus) && (!selected||d===selected));
  const guide={
    A1:"Compare distributions, confidence, agreement and predictive quality. Joint requests combine all available text fields. Per-column requests use one field at a time.",
    A2:"Compare controlled changes to the same requests. Total variation (TV) measures probability mass moved. Excess TV subtracts the replay change.",
    A3:"Compare the geometry of decision probabilities and a fixed text encoder. Spearman measures agreement in pairwise ordering. Neighbour overlap measures shared nearby examples."
  };
  byId("panel-guide").textContent=explainMeasure(metric) || guide[phase];
  drawTestChart(p,cells);
  const sortBy=byId("panel-order");
  for(const opt of sortBy.options)if(opt.value.includes("/")){
    opt.disabled=!cells.some(([m])=>m===opt.value.split("/")[1]);
    if(opt.selected && opt.disabled)sortBy.value="";
  }
  for(const format of ["csv","json"]) {
    const b=byId("panel-"+format);b.disabled=!cells.length;
    b.onclick=()=>download("patterns",cells.map(([component,dataset,value])=>({
      evaluation:phase,arm:p.arm,variant:p.variant,metric,component,dataset,value,
      ...(p===swapPanel?{status:value===null?"no_informative_requests":"measured",
        informative_requests:D.a2_checks.find(r=>r.component===component&&r.dataset===dataset)?.informative_requests??null}:{})})),format);
  }
  if(!cells.length){
    note(target,"This combination has no observations. "+(p===swapPanel?"Meaning reversal uses binary and regression tasks only. ":"")+
      "Clear the dataset or change the task to see applicable measurements.");
    action(target,"Show all applicable models and datasets",()=>{if(p)selectPanel(p);});
    return;
  }
  const values=p.cells.map(c=>c[2]).filter(Number.isFinite), low=Math.min(...values), high=Math.max(...values);
  const display=v=>Number.isInteger(v)?integer(v):fmt(v,4);
  const signedScale=low<0, radius=Math.max(Math.abs(low),Math.abs(high));
  html("b",display(signedScale?-radius:low),key);
  const legend=html("i",undefined,key);
  const tint=(hue,n)=>"color-mix(in srgb,var(--"+hue+") "+n+"%,var(--bg))";
  const fill=v=>tint(v<0?"orange":"teal",signedScale ? 37*Math.abs(v)/(radius||1):5+32*(v-low)/(high-low||1));
  legend.style.background="linear-gradient(90deg,"+(signedScale?[fill(-radius),fill(0),fill(radius)]:[fill(low),fill(high)]).join(",")+")";
  html("b",display(signedScale?radius:high),key);
  const defined=cells.filter(c=>Number.isFinite(c[2])).length;
  html("span",integer(defined)+" of "+integer(cells.length)+" estimates · colour shows magnitude"+
    (defined<cells.length?" · — means zero informative requests":""),key);
  const data = new Map(cells.map(([m,d,v])=>[m+"|"+d,v]));
  const models=distinct(cells.map(c=>c[0])), datasets=orderPanel(cells,names);
  const table=html("table",undefined,target);table.setAttribute("aria-label",arm+" "+metric);
  const tr=html("tr",undefined,html("thead",undefined,table));
  html("th","Dataset",tr);
  for(const m of models) {
    const th=html("th",undefined,tr), btn=html("button",label(m),th);
    th.setAttribute("aria-sort",sortBy.value==="asc/"+m?"ascending":sortBy.value==="desc/"+m?"descending":"none");
    btn.title=label(m)+" · sort by value";
    btn.onclick=()=>sortPanel(m);
  }
  const body=html("tbody",undefined,table);
  for (const d of datasets) {
    const row=html("tr",undefined,body);
    const name=names.get(d)?.name||d;
    const opener=html("button",name,html("td",undefined,row),"text-link");
    opener.onclick=()=>openData(d);
    for(const m of models) {
      const td=html("td",undefined,row), v=data.get(m+"|"+d);
      if(!Number.isFinite(v)){
        if(v===null && p===swapPanel){
          const button=action(td,"—",()=>openCell(m,d,asText(metric),null,p));
          button.title=name+" / "+label(m)+" · ran with zero informative requests";
          button.setAttribute("aria-label",button.title);
          button.onfocus=button.onmouseenter=()=>{detail.textContent=button.title;};
        }else td.textContent="—";
        continue;
      }
      const b=html("button",display(v),td);
      b.style.background=fill(v);
      b.title=name+" / "+label(m)+" / "+asText(metric)+" = "+v;
      b.setAttribute("aria-label",b.title);
      b.onfocus=b.onmouseenter=()=>{detail.textContent=b.title;};
      b.onclick=()=>openCell(m,d,asText(metric),v,p);
    }
  }
  detail.textContent="Select a value for details or a model heading to sort. The scale stays fixed within this test.";
}

function setupFilePicker(){
  if(!D.downloads||!/^[-\w.]+\/[-\w.]+$/.test(D.hub)||!/^[a-f0-9]{40}$/.test(D.dataset_revision))return;
  const paths=Object.keys(D.downloads);
  const archives=paths.map(p=>p.match(/^features\/([\w.-]+)\/([\w.-]+)\/(joint|per_column)\.zip$/)).filter(Boolean);
  const datasets=paths.map(p=>p.match(/^prepared\/([\w.-]+)\/data\.parquet$/)?.[1]).filter(Boolean);
  if(!datasets.length||!archives.length)return;
  const bar=byId("file-switch"),files=byId("file-links");
  const data=byId("files-data"),model=byId("files-model"),view=byId("files-view");
  bar.hidden=false;
  for(const b of bar.children)b.onclick=()=>{
    for(const choice of bar.children){
      choice.setAttribute("aria-pressed",String(choice===b));
      byId(choice.getAttribute("aria-controls")).hidden=choice!==b;
    }
  };
  function add(name,what,heading){
    if(!Object.hasOwn(D.downloads,name))return;
    const row=html("div",undefined,files),desc=html("div",undefined,row);
    html("b",heading,desc);
    const fingerprint=html("details",undefined,desc);
    html("summary","SHA-256 · "+D.downloads[name].slice(0,10)+"…",fingerprint);
    html("code",D.downloads[name],fingerprint);
    const a=html("a",what+" ↓",row);
    a.setAttribute("aria-label",heading+" · "+what);
    linkOut(a,"https://huggingface.co/datasets/"+D.hub+"/resolve/"+D.dataset_revision+"/"+name+"?download=true","huggingface.co");
  }
  function showFiles(){
    files.replaceChildren();
    add("prepared/"+data.value+"/data.parquet","Parquet","Prepared table");
    add("prepared/"+data.value+"/metadata.json","JSON","Columns, classes and folds");
    add("features/"+model.value+"/"+data.value+"/"+view.value+".zip","ZIP",label(model.value)+" · "+(view.value==="joint"?"all fields together":"one field at a time"));
  }
  function refreshViews(){
    const prior=view.value;view.replaceChildren();
    for(const key of distinct(archives.filter(a=>a[2]===data.value&&a[1]===model.value).map(a=>a[3])))
      option("files-view",key,key==="joint"?"All fields together":"One field at a time");
    if([...view.options].some(o=>o.value===prior))view.value=prior;
    showFiles();
  }
  function refreshModels(){
    const prior=model.value;model.replaceChildren();
    for(const id of distinct(archives.filter(a=>a[2]===data.value).map(a=>a[1])).sort((a,b)=>label(a).localeCompare(label(b))))
      option("files-model",id,label(id));
    if([...model.options].some(o=>o.value===prior))model.value=prior;
    refreshViews();
  }
  for(const id of datasets.sort((a,b)=>dataName(a).localeCompare(dataName(b))))option("files-data",id,dataName(id));
  data.onchange=refreshModels;model.onchange=refreshViews;view.onchange=showFiles;
  refreshModels();
}
