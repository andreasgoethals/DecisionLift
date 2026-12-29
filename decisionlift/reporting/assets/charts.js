const NS = "http://www.w3.org/2000/svg";
const fullLabel = c => D.labels[c] || c;
const label = c => {
  const full=fullLabel(c), name=full.split("/").at(-1);
  return Object.values(D.labels).filter(x=>x.split("/").at(-1)===name).length>1 ? full : name;
};
const color = c => "var(--accent)";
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
  addMeasure("utility", "Share of remaining gap closed", "higher", u);
  const axes = Object.create(null);
  D.behaviour.forEach(r => { (axes[r.axis] = axes[r.axis] || { name: r.label, better: r.better, values: {} }).values[r.component] = r.value; });
  for (const a in axes) addMeasure(a, axes[a].name, axes[a].better, axes[a].values);
  const metric = D.cost_metric;
  const c = {}; D.cost.filter(r => r.kind === "decision").forEach(r => { c[r.component] = metric ? r[metric] : null; });
  addMeasure("cost", metric === "gpu_seconds_per_1000_requests" ? "GPU-seconds per 1,000 requests" : (metric || "Cost").replaceAll("_", " "), "lower", c, true);
})();
const COMPONENTS = Object.keys(D.labels).sort((a, b) => label(a).localeCompare(label(b)));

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
  const unranked = utilityStatus(D.leaderboard?.find(r => r.component === model));
  if (unranked) {
    const section = html("div", undefined, body, "profile-axis");
    html("b", "B1 · Share of remaining gap closed", section);
    html("p", unranked + " · unranked", section);
  }
  const measures = Object.values(MEASURES).filter(m => m.has && !(unranked && m.key === "utility"));
  measures.forEach(m => {
    const timed = m.key === "cost" && D.cost_metric === "gpu_seconds_per_1000_requests";
    const hardwareOf = c => deviceName(D.cost.find(r => r.kind === "decision" && r.component === c)?.hardware);
    const device = timed ? hardwareOf(model) : null;
    const row = html("div", undefined, body, "profile-axis");
    const caption = html("div", undefined, row);
    html("strong", timed ? m.name + " · " + (device || "device unconfirmed") : m.name, caption);
    html("p", (m.better === "higher" ? "Higher is better" : "Lower is better") + (m.log ? " · log scale" : ""),
         caption, "muted");
    const plot = html("div", undefined, row);
    const stat = html("div", undefined, plot, "profile-stat");
    const W = Math.max(260, Math.floor(plot.getBoundingClientRect().width)), left = 10, right = 10, y = 16;
    const svg = el("svg", { viewBox: "0 0 " + W + " 32", role: "img", "aria-label": m.name }, plot);
    const vals = Object.entries(m.values).filter(([c, value]) => Number.isFinite(value) &&
      (!timed || c === model || (device && !device.includes(",") && hardwareOf(c) === device)));
    if (!vals.length) {
      html("span", "No comparable measurement", stat);
      return;
    }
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
    const valueText = v => m.key === "utility" || m.key === "validity" ? fmt(v*100,1)+"%" : fmt(v,m.log?1:3);
    vals.forEach(([c, v]) => { if (c !== model) el("title", {}, el("circle", { cx: x(v), cy: y, r: 4, fill: "var(--muted)", opacity: 0.45 }, svg), `${label(c)}: ${valueText(v)}`); });
    const mine = m.values[model];
    if (Number.isFinite(mine)) {
      el("circle", { cx: x(mine), cy: y, r: 7, fill: color(model), stroke: "var(--bg)", "stroke-width": 1.5 }, svg);
      const rank = 1 + measured.filter(v => m.better === "higher" ? v > mine : v < mine).length;
      html("strong", valueText(mine) + (measured.length > 1 ? " · rank " + rank + " of " + measured.length : " · no peer comparison"), stat);
      if (ci && ci.every(Number.isFinite))
        html("span", confidence(m.key) + " interval " + valueText(ci[0]) + " to " + valueText(ci[1]), stat, "muted");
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
        html("span",  "Paired intervals favour this model in " + ahead + " comparisons, the other in " + behind + " and include zero in " +
          (paired.length - ahead - behind) + " (paired " + confidence(m.key) + " intervals)", stat, "muted paired-count");
      }
    } else {
      const part = D.behaviour.find(r => r.axis === m.key && r.component === model && r.status === "partial");
      html("strong", part && Number.isFinite(part.observed_value)
        ? valueText(part.observed_value) + " on " + part.datasets + " of " + part.expected_datasets + " datasets · unranked"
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

// Never promote an observed value to a verified utility or infer a failed gate from missing data.
function utilityStatus(row) {
  if (!row || Number.isFinite(row.utility)) return "";
  const coverage = row.score_review || row.coverage_status;
  if (coverage === "pending_review") {
    const value = Number.isFinite(row.observed_utility) ? fmt(100 * row.observed_utility, 1) + "% · " : "";
    return value + "Awaiting independent review";
  }
  if (coverage === "gate_not_passed") return "Qualification gate not passed";
  if (coverage === "partial") {
    return Number.isFinite(row.datasets) && Number.isFinite(row.eligible_datasets)
      ? row.datasets + " of " + row.eligible_datasets + " eligible datasets" : "Incomplete coverage";
  }
  return "";
}

// -- Save a self-contained SVG with its resolved theme.
function savePlot(svg,name){
  const copy=svg.cloneNode(true), source=[svg,...svg.querySelectorAll("*")];
  const background=getComputedStyle(document.documentElement).getPropertyValue("--bg").trim();
  [copy,...copy.querySelectorAll("*")].forEach((item,i)=>{
    const style=getComputedStyle(source[i]);
    for(const key of ["fill","stroke","stroke-width","stroke-dasharray","opacity","font-family","font-size","font-weight","paint-order"])
      item.style.setProperty(key,style.getPropertyValue(key));
    item.removeAttribute("tabindex");item.removeAttribute("role");
  });
  const rect=el("rect",{x:0,y:0,width:"100%",height:"100%",fill:background});copy.prepend(rect);
  const a=html("a",undefined,document.body);
  a.href=URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(copy)],{type:"image/svg+xml"}));
  a.download="decisionlift-"+D.snapshot.slice(0,10)+"-"+name+".svg";
  a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
