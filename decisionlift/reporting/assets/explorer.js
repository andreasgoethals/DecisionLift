// All inputs are release metadata. Keep navigation and downloads local to the page.
const asText = s => String(s ?? "").replaceAll("_", " ");
const integer = n => Number.isFinite(n) ? n.toLocaleString("en-US") : "—";
const distinct = values => [...new Set(values.filter(v => v===0||Boolean(v)))].sort();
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
  complements:"Added value beyond three baselines",
  within_task_links:"Behaviour vs gains by dataset and predictor",
  after_tuning:"Gain over fine-tuned embeddings by model",
  label_budget:"Matched changes by training size",
  matched_associations:"Behaviour and lift on matching datasets",
  context_scores:"Study comparisons by task and predictor",
  all_tests:"Answer behaviour · individual model measurements", controls:"Answer behaviour · encoder controls and compute",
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
  if (!count) continue;
  const row = html("div",undefined,byId("download-list"));
  html("span",title,row);
  html("small",integer(count),row);
  for (const type of ["csv","json"]) {
    const b = html("button",type.toUpperCase(),row);
    b.setAttribute("aria-label", "Download " + title + " " + type);
    b.onclick = () => download(key,key==="all_tests"?testRecords():rows,type);
  }
}

function setupFilePicker(){
  if(!D.downloads||!/^[-\w.]+\/[-\w.]+$/.test(D.hub)||!/^[a-f0-9]{40}$/.test(D.dataset_revision))return;
  const paths=Object.keys(D.downloads);
  const archives=paths.map(p=>p.match(/^features\/([\w.-]+)\/([\w.-]+)\/(joint|per_column)\.zip$/)).filter(Boolean);
  const datasets=paths.map(p=>p.match(/^prepared\/([\w.-]+)\/data\.parquet$/)?.[1]).filter(Boolean);
  for(const [, ,id] of archives)if(!datasets.includes(id))datasets.push(id);
  if(!datasets.length)return;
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
    for(const field of [model,view])field.parentElement.hidden=!model.options.length;
    refreshViews();
  }
  for(const id of datasets.sort((a,b)=>dataName(a).localeCompare(dataName(b))))option("files-data",id,dataName(id));
  data.onchange=refreshModels;model.onchange=refreshViews;view.onchange=showFiles;
  refreshModels();
}
