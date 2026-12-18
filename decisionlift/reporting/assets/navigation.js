
const GROUPS = {
  home:["Summary","Benchmark results"],
  data:["Data","Which prediction tasks and text fields are in the benchmark?"],
  answers:["Group A · Behaviour","What does the model recognise in text, and what changes its answers?"],
  utility:["Group B · Added value","How much does a tabular predictor gain from the same answers?"],
  synthesis:["Synthesis","How do behaviour, prediction and the cost of extracting features relate?"]
};
const VIEWS = [
  ["home","Release summary",drawHome,"home"],
  ["catalogue","Datasets",drawCatalogue,"data"],
  ["comparison","Model overview",drawComparison,"answers"],
  ["datasets","Scores by dataset",drawDatasets,"answers"],
  ["duel","Compare two models",drawDuel,"answers"],
  ["patterns","All Group A tests",drawPatterns,"answers"],
  ["profiles","Model profiles",linkedProfile,"answers"],
  ["leaderboard","Predictive gains",drawLeaderboard,"utility"],
  ["predictors","Results by predictor",drawGainView,"utility"],
  ["pareto","Trade-offs",()=>scatter("pareto-body",px.value,py.value,true),"synthesis"],
  ["behaviour","Compare measures",()=>scatter("behaviour-body",bx.value,by.value,false),"synthesis"]
];
const keys = Object.keys(MEASURES).filter(k=>MEASURES[k].has);
const firstMeasured = (list, fallback) => list.find(k => MEASURES[k] && MEASURES[k].has) || fallback;
const px = options("pareto-x", keys, "cost");
const py = options("pareto-y", keys, firstMeasured(["utility", "binary_auc", "multiclass_auc", "stability", "calibration", "validity"], "utility"));
const behaviourKeys = keys.filter(k => !["utility", "cost"].includes(k));
const bx = options("behaviour-x", behaviourKeys, firstMeasured(behaviourKeys, behaviourKeys[0]));
const by = options("behaviour-y", keys, firstMeasured(["utility", "cost"], "utility"));
const pm = document.getElementById("profile-model");
COMPONENTS.forEach(c => { const o = html("option", label(c), pm); o.value = c; });
const ds = document.getElementById("dataset-measure");
[...new Set(D.site_per_dataset.map(r => r.measure))].forEach(m => { const o = html("option", MEASURES[m] ? MEASURES[m].name : m, ds); o.value = m; });
const nav = document.getElementById("nav");
function show(id) {
  const view=VIEWS.find(v=>v[0]===id) || VIEWS[0];
  const [name,,render,group]=view;
  const compact=byId("compact-nav");
  if(compact.dataset.group!==group){
    compact.replaceChildren();
    for(const [key,title,,g] of VIEWS)if(g===group)option("compact-nav",key,title);
    compact.dataset.group=group;
  }
  compact.value=name;
  byId("question").textContent=GROUPS[group][1];
  byId("nav").parentNode.classList.toggle("single",VIEWS.filter(v=>v[3]===group).length<2);
  byId("coverage-note").textContent=coverageLabels[group];
  for (const btn of byId("sections").children) {
    const active=btn.dataset.group===group;
    btn.classList.toggle("on",active);
    btn.setAttribute("aria-pressed",String(active));
    if(active)btn.setAttribute("aria-current","true");else btn.removeAttribute("aria-current");
  }
  for(const [key] of VIEWS) byId(key).classList.toggle("on",key===name);
  for (const btn of nav.children) {
    btn.hidden=btn.dataset.group!==group;
    btn.classList.toggle("on",btn.dataset.view===name);
    btn.setAttribute("aria-pressed",String(btn.dataset.view===name));
    if(btn.dataset.view===name)btn.setAttribute("aria-current","page");else btn.removeAttribute("aria-current");
  }
  render();
}
function navigate(id) {
  byId("mismatch").hidden=true;show(id);rememberView(id);
  const subnav=byId("nav").parentNode;
  if(subnav.getBoundingClientRect().top<0)subnav.scrollIntoView({block:"start"});
}
for(const [group,[name]] of Object.entries(GROUPS)) {
  const b=html("button",name,byId("sections"));b.dataset.group=group;
  b.onclick=()=>navigate(VIEWS.find(v=>v[3]===group)[0]);
}
byId("compact-nav").onchange=e=>{
  if(e.target.value==="comparison")scoreView(useScale()?"summary":"overview");
  navigate(e.target.value);
};
for(const [id,title,,group] of VIEWS) {
  const b=html("button",title,nav);
  b.dataset.group=group;b.dataset.view=id;b.onclick=()=>{if(id==="comparison")byId("axis-view").value=useScale()?"summary":"overview";navigate(id);};
}
[px, py].forEach(s => s.addEventListener("change", () => show("pareto")));
[bx, by].forEach(s => s.addEventListener("change", () => show("behaviour")));
pm.addEventListener("change", () => show("profiles"));
ds.addEventListener("change", () => show("datasets"));
const measuredModels = new Set(D.behaviour.filter(r => Number.isFinite(r.observed_value) || Number.isFinite(r.value)).map(r => r.component));
const incomplete = D.behaviour.filter(r => r.axis === "validity" && r.status === "partial").length;
byId("subtitle").textContent=D.suite+"  ·  "+D.snapshot.slice(0,8);
const inconclusive = D.a2_checks.filter(r => r.measured > 0 && r.informative_requests === 0);
const drifted = D.a2_checks.filter(r => r.archive_above_tolerance > 0);
if (inconclusive.length || drifted.length) {
  document.getElementById("checks").hidden = false;
  document.getElementById("check-count").textContent =
    "Across all models · " + inconclusive.length + " inconclusive comparisons · " + drifted.length + " model–dataset pairs above replay tolerance";
  const checks = html("table", undefined, document.getElementById("check-table"));
  const header = html("tr", undefined, checks);
  for (const field of ["Model", "Dataset", "Check", "Count", "Largest difference", "Tolerance"]) html("th", field, header);
  for (const [rows, replay] of [[inconclusive, false], [drifted, true]]) {
    for (const r of rows) {
      const tr = html("tr", undefined, checks);
      const count = replay ? r.archive_above_tolerance + " / " + r.archive_checked : "0 / " + r.measured;
      for (const field of [label(r.component), dataName(r.dataset), replay ? "Above tolerance" : "Informative", count,
          replay ? fmt(r.archive_max_difference, 5) : "–", replay ? fmt(r.archive_tolerance, 4) : "–"]) html("td", field, tr);
    }
  }
}
const reviewedUtility = D.leaderboard.filter(r => Number.isFinite(r.utility)).length;
if(!reviewedUtility)byId("coverage").querySelector('[value="utility"]')?.remove();
const coverageLabels={
  home:measuredModels.size+" models · "+D.dataset_count+" datasets",
  data:"Catalogue counts · "+D.dataset_count+" datasets",
  answers:measuredModels.size+" measured models"+(incomplete?" · "+incomplete+" with partial meaning checks":""),
  utility:reviewedUtility ? reviewedUtility+" ranked models" : "No reviewed Group B scores in this release",
  synthesis:reviewedUtility ? "Only complete measures enter the plot" : "Showing Group A and extraction cost"
};
document.getElementById("headline-info").textContent = (D.headline.status==="proposed_pending_owner_confirmation"?"Proposed rule · awaiting confirmation":D.headline.status==="confirmed"?"Fixed scoring rule":asText(D.headline.status)) +
  " · " + D.headline.strong_predictors.map(p => D.predictor_labels[p] || p).join(", ");
html("span","DecisionLift  /  "+D.snapshot.slice(0,12),byId("footer"));
html("span","Filters select evidence. Published scores and comparison cohorts stay fixed.",byId("footer"));
const openDownload=html("button","All tables ↓",byId("footer"));
openDownload.onclick=()=>byId("download-panel").showModal();
