"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const NS = "http://www.w3.org/2000/svg";
const fullLabel = c => D.labels[c] || c;
const label = c => {
  const full=fullLabel(c), name=full.split("/").at(-1);
  return Object.values(D.labels).filter(x=>x.split("/").at(-1)===name).length>1 ? full : name;
};
const color = c => D.colors[c] || "var(--accent)";
const fmt = (v, d = 3) => v === null || v === undefined ? "–" : Number(v).toFixed(d).replace(/^-0(?=\.0+$|$)/,"0");
function el(tag, attrs, parent, text) {
  const n = document.createElementNS(NS, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (text !== undefined) n.textContent = text;
  if (parent) parent.appendChild(n);
  return n;
}
function html(tag, text, parent, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  if (parent) parent.appendChild(n);
  return n;
}
function note(parent, text) { parent.innerHTML = ""; html("p", text, parent, "note"); }
function ticks(lo, hi, n = 5) {
  const step = Math.pow(10, Math.floor(Math.log10((hi - lo) / n || 1)));
  const m = [1, 2, 5, 10].find(f => (hi - lo) / (step * f) <= n) * step;
  const out = [];
  // Multiply rather than accumulate, so a tick meant to be zero is exactly zero.
  const first = Math.ceil(lo / m);
  for (let i = 0; out.length <= n + 1; i++) {
    const t = (first + i) * m;
    if (t > hi + m * 1e-9) break;
    out.push(Math.abs(t) < m * 1e-9 ? 0 : +t.toPrecision(10));
  }
  return out;
}
function scale(lo, hi, a, b, log) {
  if (log) { const L = Math.log10(lo), H = Math.log10(hi); return v => a + (Math.log10(v) - L) / (H - L || 1) * (b - a); }
  return v => a + (v - lo) / (hi - lo || 1) * (b - a);
}
function extent(values, pad = 0.05) {
  let lo = Math.min(...values), hi = Math.max(...values);
  if (lo === hi) { lo -= 0.5; hi += 0.5; }
  const p = (hi - lo) * pad; return [lo - p, hi + p];
}

// -- measures: one value per model for every axis ----------------------------------------
const MEASURES = Object.create(null);
function addMeasure(key, name, better, values, log) {
  const finite = Object.values(values).filter(Number.isFinite);
  MEASURES[key] = { key, name, better, values, log: !!log && finite.every(v => v > 0), has: finite.length > 0 };
}
(function () {
  const u = {}; D.leaderboard.forEach(r => { u[r.component] = r.utility; });
  addMeasure("utility", "Primary utility", "higher", u);
  const axes = Object.create(null);
  D.behaviour.forEach(r => { (axes[r.axis] = axes[r.axis] || { name: r.label, better: r.better, values: {} }).values[r.component] = r.value; });
  for (const a in axes) addMeasure(a, axes[a].name, axes[a].better, axes[a].values);
  const metric = D.cost_metric;
  const c = {}; D.cost.forEach(r => { c[r.component] = metric ? r[metric] : null; });
  addMeasure("cost", metric === "gpu_seconds_per_1000_requests" ? "GPU-seconds per 1,000 requests" : (metric || "Cost").replaceAll("_", " "), "lower", c, true);
})();
const COMPONENTS = Object.keys(D.labels).sort((a, b) => label(a).localeCompare(label(b)));

function sortableTable(parent, rows, columns, initial, ascending) {
  const table = html("table", undefined, parent);
  const head = html("tr", undefined, html("thead", undefined, table));
  const body = html("tbody", undefined, table);
  let selected = initial, asc = ascending;
  function render() {
    const field = columns[selected];
    const ordered = rows.slice().sort((a, b) => {
      const x = field.value(a), y = field.value(b);
      const missing = v => v == null || (typeof v === "number" && !Number.isFinite(v));
      if (missing(x) || missing(y)) return Number(missing(x)) - Number(missing(y));
      return (typeof x === "string" ? x.localeCompare(y) : x - y) * (asc ? 1 : -1);
    });
    [...head.children].forEach((th, i) => th.setAttribute("aria-sort", i === selected ? (asc ? "ascending" : "descending") : "none"));
    body.replaceChildren();
    ordered.forEach(r => {
      const row = html("tr", undefined, body);
      columns.forEach(c => c.build ? c.build(html("td",undefined,row),r) : html("td", c.display ? c.display(r) : c.value(r), row));
    });
  }
  columns.forEach((c, i) => {
    const th = html("th", undefined, head);
    const button = html("button", c.name, th);
    button.type = "button";
    if (c.hint) button.title = c.hint;
    th.addEventListener("click", () => { asc = selected === i ? !asc : true; selected = i; render(); });
  });
  render();
}

// -- leaderboard -------------------------------------------------------------------------
function drawLeaderboard() {
  const body = document.getElementById("leaderboard-body");
  const rows = D.leaderboard.filter(r => Number.isFinite(r.utility)).sort((a, b) => b.utility - a.utility);
  const partial = D.leaderboard.filter(r => r.coverage_status === "partial" && Number.isFinite(r.datasets));
  const review = D.leaderboard.filter(r => r.coverage_status === "complete" && r.score_review === "pending_review" && Number.isFinite(r.observed_utility));
  const verification = r => ({verified: "verified", self_reported: "self-reported", not_accepted: "gate not accepted",
    not_required: "no gate required", no_record: "no gate record"}[r.qualification] || "–");
  function showPartial() {
    if (review.length) {
      html("h3", "Complete measurements pending independent review (unranked)", body);
      review.forEach(r => html("p", label(r.component) + " · observed utility " + fmt(r.observed_utility, 4) +
        " · gates " + verification(r) + " · pending review", body));
    }
    if (!partial.length) return;
    html("h3", "Partial coverage (unranked)", body);
    partial.forEach(r => html("p", label(r.component) + ": " + r.datasets + " of " +
      (r.eligible_datasets ?? "an undetermined number of") + " eligible datasets", body));
  }
  if (!rows.length) {
    note(body, partial.length || review.length ? "No verified complete comparison is available yet." :
      "Primary utility awaits reviewed scores from held-out predictions.");
    showPartial();
    return;
  }
  body.innerHTML = "";
  const W = 940, row = 26, top = 10, left = 150, right = 30, H = top + rows.length * row + 40;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "group", "aria-label": "Leaderboard" }, body);
  const [lo, hi] = extent([0, ...rows.flatMap(r => [r.ci_low ?? r.utility, r.ci_high ?? r.utility])]);
  const x = scale(lo, hi, left, W - right);
  ticks(lo, hi).forEach(t => { el("line", { x1: x(t), x2: x(t), y1: top, y2: H - 30, class: "grid" }, svg); el("text", { x: x(t), y: H - 12, "text-anchor": "middle", class: "tick" }, svg, t); });
  el("line", { x1: x(0), x2: x(0), y1: top, y2: H - 30, stroke: "var(--muted)" }, svg);
  rows.forEach((r, i) => {
    const y = top + i * row + row / 2;
    el("text", { x: left - 10, y: y + 4, "text-anchor": "end" }, svg, label(r.component).length>20?label(r.component).slice(0,18)+"…":label(r.component));
    if (Number.isFinite(r.ci_low) && Number.isFinite(r.ci_high)) el("line", { x1: x(r.ci_low), x2: x(r.ci_high), y1: y, y2: y, stroke: "var(--front)" }, svg);
    const dot = el("circle", { cx: x(r.utility), cy: y, r: 6, fill: color(r.component) }, svg);
    enableMark(dot,label(r.component)+" · "+fmt(r.utility,4),()=>openProfile(r.component));
    el("title", {}, dot, `${label(r.component)}: ${fmt(r.utility, 4)} [${fmt(r.ci_low, 4)}, ${fmt(r.ci_high, 4)}], ${r.datasets} datasets`);
  });
  const measure = (name, key, digits) => ({name, value: r => r[key], display: r => fmt(r[key], digits)});
  if(rows.some(r=>Number.isFinite(r.relative_score)))
    html("p","Secondary 0–1 score · rescale raw changes against all ranked models within a dataset and predictor. Average over predictors, then datasets with a complete untied range. Even 1 can mean a loss.",body,"guide");
  sortableTable(body, rows, [
    {name: "Model", value: r => label(r.component)}, measure("Primary gain", "utility", 4),
    ...(rows.some(r=>Number.isFinite(r.relative_score))?[measure("Secondary 0–1","relative_score",4)]:[]),
    {name: +(100 * (D.confidence_levels?.utility ?? .95)).toPrecision(6) + "% interval", value: r => r.ci_low, hint: "Sort by lower confidence bound",
     display: r => `[${fmt(r.ci_low, 4)}, ${fmt(r.ci_high, 4)}]`},
    {name: "Datasets", value: r => r.datasets}, {name: "Verification", value: verification,
     hint: "Gate status: independently verified or self-reported"},
    measure("Beats best structured", "beats_best_structured_rate", 2),
    measure("Over frozen encoder", "gain_over_frozen_embeddings", 4), measure("Share of TAR gain", "tar_gain_share", 2)
  ], 1, false);
  showPartial();
}

// -- model profiles ----------------------------------------------------------------------
function drawProfile() {
  const confidence = key => {
    const level = D.confidence_levels?.[key === "utility" ? "utility" : "behaviour"] ?? .95;
    return +(100 * level).toPrecision(6) + "%";
  };
  const body = document.getElementById("profile-body"); body.innerHTML = "";
  const model = document.getElementById("profile-model").value;
  const record = D.models.find(r => r.component === model);
  if (record) {
    const info = html("div", undefined, body, "model-info");
    const details = [record.provider, record.family, record.access, record.training].filter(Boolean);
    if (details.length) html("p", details.map(x => x.replaceAll("_", " ")).join(" · "), info);
    if (record.revision) html("p", "Revision " + record.revision, info, "muted");
    Object.entries(record).filter(([k, v]) => k.startsWith("gate_") && v && v !== "campaign_gate" && v !== "no_record")
      .forEach(([k, v]) => html("p", "Gate " + k.slice(5) + " · " +
        ({accepted: "independently verified", self_reported: "self-reported", not_accepted: "not accepted"}[v] || v), info));
  }
  const measures = Object.values(MEASURES).filter(m => m.has);
  measures.forEach(m => {
    const row = html("div", undefined, body, "profile-axis");
    const caption = html("div", undefined, row);
    html("strong", m.name, caption);
    html("p", (m.better === "higher" ? "Higher is better" : "Lower is better") + (m.log ? " · log scale" : ""),
         caption, "muted");
    const plot = html("div", undefined, row);
    const stat = html("div", undefined, plot, "profile-stat");
    const W = Math.max(260, Math.floor(plot.getBoundingClientRect().width)), left = 10, right = 10, y = 16;
    const svg = el("svg", { viewBox: "0 0 " + W + " 32", role: "img", "aria-label": m.name }, plot);
    const vals = Object.entries(m.values).filter(([, value]) => Number.isFinite(value));
    const measured = vals.map(([, value]) => value);
    const intervals = m.key === "utility" ? D.leaderboard.filter(r => Number.isFinite(r.utility)) :
      D.behaviour.filter(r => r.axis === m.key && Number.isFinite(r.value));
    const bounds = Object.fromEntries(intervals.map(r => [r.component, [r.ci_low, r.ci_high]]));
    const domain = [...measured, ...Object.values(bounds).flat().filter(Number.isFinite)];
    const [lo, hi] = m.log ? [Math.min(...domain) / 1.3, Math.max(...domain) * 1.3] : extent(domain);
    const x = scale(lo, hi, left, W - right, m.log);
    const ci = bounds[model];
    el("line", { x1: left, x2: W - right, y1: y, y2: y, class: "grid" }, svg);
    if (ci && ci.every(Number.isFinite)) {
      el("line", { x1: x(ci[0]), x2: x(ci[1]), y1: y, y2: y, stroke: color(model), "stroke-width": 3 }, svg);
    }
    vals.forEach(([c, v]) => { if (c !== model) el("title", {}, el("circle", { cx: x(v), cy: y, r: 4, fill: "var(--muted)", opacity: 0.45 }, svg), `${label(c)}: ${fmt(v, 4)}`); });
    const mine = m.values[model];
    if (Number.isFinite(mine)) {
      el("circle", { cx: x(mine), cy: y, r: 7, fill: color(model), stroke: "var(--bg)", "stroke-width": 1.5 }, svg);
      const rank = 1 + measured.filter(v => m.better === "higher" ? v > mine : v < mine).length;
      html("strong", fmt(mine, m.log ? 1 : 3) + " · rank " + rank + " of " + measured.length, stat);
      if (ci && ci.every(Number.isFinite))
        html("span", confidence(m.key) + " interval " + fmt(ci[0]) + " to " + fmt(ci[1]), stat, "muted");
      // A rank alone overstates certainty: count paired comparisons whose interval excludes zero.
      const paired = (D.model_differences || []).filter(r => r.measure === m.key &&
        (r.component_a === model || r.component_b === model) && Number.isFinite(r.ci_low) && Number.isFinite(r.ci_high));
      if (paired.length) {
        let ahead = 0, behind = 0;
        for (const r of paired) {
          const flip = r.component_b === model, lo = flip ? -r.ci_high : r.ci_low, hi = flip ? -r.ci_low : r.ci_high;
          const [good, bad] = m.better === "lower" ? [hi < 0, lo > 0] : [lo > 0, hi < 0];
          if (good) ahead++; else if (bad) behind++;
        }
        html("span", "Clearly ahead of " + ahead + " · clearly behind " + behind + " · not clearly different from " +
          (paired.length - ahead - behind) + " (paired " + confidence(m.key) + " intervals)", stat, "muted paired-count");
      }
    } else {
      const part = D.behaviour.find(r => r.axis === m.key && r.component === model && r.status === "partial");
      html("strong", part && Number.isFinite(part.observed_value)
        ? fmt(part.observed_value) + " on " + part.datasets + " of " + part.expected_datasets + " datasets · unranked"
        : "No measurement for this model", stat);
    }
    const companion = D.behaviour.find(r => r.axis === m.key && r.component === model && r.companion_metric);
    if (companion && Number.isFinite(companion.companion_value))
      html("p", (companion.companion_label || companion.companion_metric) + " " + fmt(companion.companion_value), plot, "muted");
  });
  const diffBody = document.getElementById("difference-body"); diffBody.innerHTML = "";
  const diffs = (D.model_differences || []).filter(r => r.component_a === model || r.component_b === model).map(r => {
    const flip = r.component_b === model;
    const reverse = value => Number.isFinite(value) ? -value : null;
    const low = flip ? reverse(r.ci_high) : r.ci_low, high = flip ? reverse(r.ci_low) : r.ci_high;
    const interval = Number.isFinite(low) && Number.isFinite(high)
      ? confidence(r.measure) + " [" + fmt(low) + ", " + fmt(high) + "]" : "–";
    return { measure: r.measure, other: flip ? r.component_a : r.component_b, better: r.better, datasets: r.datasets,
      difference: flip ? reverse(r.difference) : r.difference,
      low, high, interval };
  });
  profileDifferences(diffBody,diffs,model);
  const missing = Object.values(MEASURES).filter(m => m.key!=="utility"&&!m.has).map(m => m.name);
  missing.forEach(name => html("p", name + " has no ranked values in this release.", body, "muted"));
}

// -- per-dataset table -------------------------------------------------------------------
function drawDatasets() { drawMatrix(); }

// -- scatter with Pareto front -----------------------------------------------------------
function scatter(bodyId, xKey, yKey, front) {
  const body = document.getElementById(bodyId); body.innerHTML = "";
  const X = MEASURES[xKey], Y = MEASURES[yKey];
  if (!X || !Y) { note(body, "This suite has no measures configured for this comparison."); return; }
  if (!X.has || !Y.has) {
    note(body, "Not yet measured: " + [X, Y].filter(m => !m.has).map(m => m.name).join(" and ") + ". Choose measured axes above.");
    return;
  }
  const pts = COMPONENTS.map(c => ({ c, x: X.values[c], y: Y.values[c] })).filter(p => Number.isFinite(p.x) && Number.isFinite(p.y) && (!X.log || p.x > 0) && (!Y.log || p.y > 0));
  if (!pts.length) { note(body, "No model is measured on both axes."); return; }
  const scope=bodyId.split("-")[0], labels=byId(scope+"-labels").value;
  const highlight=byId(scope+"-highlight").value;
  const small = body.clientWidth < 620;
  const W = small ? Math.max(293,body.clientWidth) : Math.min(1040,body.clientWidth), H = small ? 350 : 420;
  const l = small ? 46 : 70, r = small ? 14 : 30, t = 20, b = small ? 38 : 50;
  if(small) html("p","↑ y · "+Y.name+" ("+Y.better+" is better"+(Y.log?", log scale":"")+")",body,"guide");
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "group", "aria-label": `${Y.name} versus ${X.name}` }, body);
  if(small){
    const labels=[[X,"x",H-3],[Y,"y",11]];
    for(const [metric,k,baseline] of labels){
      const name=k+" · "+caption(metric.key)+(metric.log?" (log scale)":"")+" · "+metric.better+" is better";
      el("text",{x:W/2,y:baseline,"text-anchor":"middle",class:"tick"},svg,name);
    }
  }
  const padZero=(m,arr)=>!m.log&&byId(scope+"-bounds").value==="zero"?[0,...arr]:arr;
  const [x0, x1] = X.log ? [Math.min(...pts.map(p => p.x)) / 1.3, Math.max(...pts.map(p => p.x)) * 1.3] : extent(padZero(X,pts.map(p => p.x)));
  const [y0, y1] = Y.log ? [Math.min(...pts.map(p => p.y)) / 1.3, Math.max(...pts.map(p => p.y)) * 1.3] : extent(padZero(Y,pts.map(p => p.y)), 0.08);
  const x = scale(x0, x1, l, W - r, X.log), y = scale(y0, y1, H - b, t, Y.log);
  const axisTicks = (lo, hi, log) => {
    if (!log) return ticks(lo, hi);
    const values = [];
    for (let power = Math.floor(Math.log10(lo)); power <= Math.ceil(Math.log10(hi)); power++) {
      for (const factor of [1, 2, 5]) {
        const value = factor * 10 ** power;
        if (value >= lo && value <= hi) values.push(value);
      }
    }
    return values.length ? values : [Number(Math.sqrt(lo * hi).toPrecision(3))];
  };
  const allTicks = axisTicks(x0, x1, X.log);
  const xt = small ? allTicks.filter((_,i)=>i % Math.ceil(allTicks.length/4)===0) : allTicks;
  xt.forEach(v => { el("line", { x1: x(v), x2: x(v), y1: t, y2: H - b, class: "grid" }, svg); el("text", { x: x(v), y: H - b + 16, "text-anchor": "middle", class: "tick" }, svg, v); });
  axisTicks(y0, y1, Y.log).forEach(v => { el("line", { x1: l, x2: W - r, y1: y(v), y2: y(v), class: "grid" }, svg); el("text", { x: l - 6, y: y(v) + 4, "text-anchor": "end", class: "tick" }, svg, v); });
  if(!small) el("text", { x: (l + W - r) / 2, y: H - 10, "text-anchor": "middle" }, svg, `${X.name} (${X.better} is better${X.log ? ", log" : ""})`);
  if(!small) el("text", { x: 14, y: (t + H - b) / 2, "text-anchor": "middle", transform: `rotate(-90 14 ${(t + H - b) / 2})` }, svg, `${Y.name} (${Y.better} is better${Y.log ? ", log" : ""})`);
  const optimal=new Set();
  if (front) {
    const sx = X.better === "higher" ? -1 : 1, sy = Y.better === "higher" ? 1 : -1;
    const keep = pts.filter(p => !pts.some(q => sx * q.x <= sx * p.x && sy * q.y >= sy * p.y && (q.x !== p.x || q.y !== p.y)));
    keep.forEach(r=>optimal.add(r.c));
    keep.sort((a, b) => sx * a.x - sx * b.x);
    let d = ""; keep.forEach((p, i) => { d += i === 0 ? `M${x(p.x)},${y(p.y)}` : `H${x(p.x)}V${y(p.y)}`; });
    el("path", { d, fill: "none", stroke: "var(--front)", "stroke-width": 1.2 }, svg);
  }
  // Keep the plotted values fixed. Fit short names into vacant space around each point.
  const readout=html("div",undefined,body,"readout");
  readout.textContent="Select a point for the model profile. "+pts.length+" models have both measures."+
    (front?" Rings identify the "+optimal.size+" models on the frontier.":"");
  const unavailable=highlight&&!pts.some(r=>r.c===highlight);
  if(unavailable){
    const absent=[X,Y].filter(m=>!Number.isFinite(m.values[highlight])).map(m=>caption(m.key));
    html("p",label(highlight)+" has no complete value for "+absent.join(" and ")+". The plot keeps only models with both measures.",body,"note");
  }
  const values=pts.map(p=>({component:p.c,model:label(p.c),x_measure:xKey,x:p.x,y_measure:yKey,y:p.y,...(front?{frontier:optimal.has(p.c)}:{})}));
  const tools=html("div",undefined,body,"tools");
  for(const ext of ["csv","json"])action(tools,ext.toUpperCase()+" ↓",()=>download(scope+"-points",values,ext));
  action(tools,"Save chart · SVG",()=>savePlot(svg,scope));
  const occupied = pts.map(p => [x(p.x)-8, y(p.y)-8, x(p.x)+8, y(p.y)+8]);
  pts.forEach(p => {
    const cx = x(p.x), cy = y(p.y);
    const g = el("g", {tabindex:0,role:"button","aria-label":label(p.c)+" · open model profile"}, svg);
    const open=()=>{pm.value=p.c;navigate("profiles");};
    g.addEventListener("click",open);
    g.addEventListener("keydown",event=>{if(event.key==="Enter" || event.key===" "){event.preventDefault();open();}});
    const active=highlight===p.c;
    const desc=label(p.c)+" · "+caption(xKey)+" "+fmt(p.x,4)+" · "+caption(yKey)+" "+fmt(p.y,4)+(optimal.has(p.c)?" · frontier":"");
    g.setAttribute("aria-label",desc+" · open profile");
    g.onfocus=g.onmouseenter=()=>{readout.textContent=desc;};
    if(active)readout.textContent=desc;
    if(optimal.has(p.c)||active)el("circle",{cx,cy,r:active?11:9,stroke:active?"var(--blue)":"var(--front)",fill:"none","stroke-width":active?3:1.6},g);
    el("circle", { cx, cy, r: 6, fill: color(p.c), stroke:"var(--bg)", "stroke-width":1.1 }, g);
    el("title", {}, g, label(p.c) + " · " + X.name + " " + fmt(p.x, 4) + " · " + Y.name + " " + fmt(p.y, 4));
    if(!active && (labels==="none" || labels==="front"&&!optimal.has(p.c)))return;
    const text = el("text", {class: "point-name", stroke: "var(--bg)", "stroke-width": 3,
      "paint-order": "stroke"}, g, label(p.c));
    const width = Math.ceil(text.getComputedTextLength());
    for (const dy of [0, -16, 16, -32, 32]) {
      for (const dx of [10, -10-width, -width/2]) {
        const ax = cx + dx, ay = cy + dy;
        if (ax < l || ax + width > W - 4 || ay < t || ay > H - b - 8) continue;
        if (occupied.some(([x0,y0,x1,y1]) => ax < x1 && ax+width > x0 && ay-7 < y1 && ay+7 > y0)) continue;
        occupied.push([ax-2, ay-8, ax+width+2, ay+8]);
        text.setAttribute("x", ax);
        text.setAttribute("y", ay+4);
        return;
      }
    }
    text.remove();
  });
  const details = html("details", undefined, body);
  html("summary", "Exact values for all " + pts.length + " models on both axes", details);
  sortableTable(html("div", undefined, details, "scroll"), pts, [
    {name: "Model", value: p => label(p.c)}, {name: "Component ID", value: p => p.c},
    {name: X.name, value: p => p.x, display: p => fmt(p.x, 5)},
    {name: Y.name, value: p => p.y, display: p => fmt(p.y, 5)}
  ], 0, true);
}

// -- wiring ------------------------------------------------------------------------------
function options(id, keys, value) {
  const s = document.getElementById(id);
  keys.forEach(k => { const o = html("option", MEASURES[k] ? MEASURES[k].name + (MEASURES[k].has ? "" : " (not yet measured)") : k, s); o.value = k; });
  s.value = value; return s;
}
