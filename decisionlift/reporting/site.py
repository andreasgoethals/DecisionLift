"""A static, offline results page in the style of MulTaBench: `index.html` plus `data/*.csv`.

Built from the summary tables only. The page has no external requests: CSS and the plain
JavaScript SVG charts are inline, and the same tables are embedded as JSON so the page opens
from `file://`; `data/*.csv` are the downloadable copies. Light and dark follow the reader's
`prefers-color-scheme`. Views: leaderboard with intervals, model profiles, per-dataset table,
utility-vs-cost Pareto front and behaviour-vs-utility (any two axes can be chosen; a view
whose data are not yet measured says so). Building the page never publishes it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from decisionlift.reporting import style

TABLES = ("leaderboard", "behaviour", "cost", "site_per_dataset", "models", "model_differences")
DOWNLOADS = (*TABLES, "predictor_matrix", "paired_gains", "rank_agreement", "metric_intervals")
#: Card tags (Hugging Face Space front matter).
TAGS = ("benchmark", "leaderboard", "tabular", "text", "decision-models", "llm-evaluation")


def _records(frame: pd.DataFrame) -> list[dict]:
    out = []
    for row in frame.to_dict("records"):
        clean = {}
        for key, value in row.items():
            if hasattr(value, "item"):
                value = value.item()
            if isinstance(value, float) and not math.isfinite(value):
                value = None
            clean[str(key)] = value
        out.append(clean)
    return out


def payload(summaries: dict, labels: dict) -> dict:
    sources = summaries["_sources"]
    components = sorted(set(summaries["leaderboard"].component) | set(summaries["behaviour"].component))
    models = summaries["models"]
    if {"kind", "component", "display_name"} <= set(models):
        defaults = models[models.kind.eq("decision")].set_index("component").display_name.dropna().to_dict()
        labels = {**defaults, **labels}
    return {"suite": sources["suite"], "suite_version": sources["suite_version"], "records": sources["records"],
            "headline": sources["headline"], "cost_metric": sources.get("cost_metric", "gpu_seconds_per_1000_requests"),
            "labels": {c: labels.get(c, c) for c in components},
            "colors": {c: style.decision_color(c) for c in components},
            "predictor_labels": dict(style.PREDICTOR_LABELS),
            **{name: _records(summaries[name]) for name in TABLES}}


def repository_url() -> str | None:
    """The `Repository` project URL of the installed `decisionlift` distribution, if declared."""
    from importlib import metadata

    try:
        urls = metadata.metadata("decisionlift").get_all("Project-URL") or []
    except metadata.PackageNotFoundError:
        return None
    for entry in urls:
        label, _, url = entry.partition(",")
        if label.strip().lower() in {"repository", "source", "source code"} and url.strip():
            return url.strip().rstrip("/")
    return None


def _code_links(hub: dict | None) -> str:
    """Licence and catalogue sentence; links come from the suite `hub.repository` or package metadata."""
    repository = ((hub or {}).get("repository") or repository_url() or "").rstrip("/")
    licence = f"([MIT licence]({repository}/blob/main/LICENSE))" if repository else "(MIT licence)"
    catalogue = (f"The [DecisionLift catalogue]({repository}/tree/main/decisionlift/datasets)" if repository
                 else "The DecisionLift catalogue (`decisionlift/datasets/`)")
    return (f"The `license: mit` above covers the DecisionLift code and this page only {licence}; "
            "the data are not relicensed. The dataset table below identifies the sources used by this suite. "
            f"{catalogue} documents the bundled datasets. ")


def front_matter(summaries: dict, hub: dict | None = None) -> str:
    """Card front matter: the code licence, tags and the datasets behind the page."""
    published = (hub or {}).get("dataset")
    datasets = [published] if published else [d["id"] for d in summaries["_sources"].get("datasets", []) if d.get("id")]
    lines = ["---", "title: DecisionLift", "short_description: Decision models for text-rich tabular data",
             "sdk: static", "app_file: index.html", "license: mit", "tags:", *(f"- {t}" for t in TAGS)]
    if datasets:
        lines += ["datasets:", *(f"- {d}" for d in datasets)]
    return "\n".join([*lines, "---", ""]) + "\n"


def write_site_manifest(out: Path) -> Path:
    """`MANIFEST.json` with the SHA-256 of every page file (index, card, data/*.csv)."""
    from decisionlift.core.utils.files import atomic_text
    from decisionlift.results import artifacts

    files = {p.relative_to(out).as_posix(): {"sha256": artifacts.sha256_file(p), "bytes": p.stat().st_size}
             for p in sorted(Path(out).rglob("*")) if p.is_file() and p.name != artifacts.MANIFEST}
    target = Path(out) / artifacts.MANIFEST
    atomic_text(target, json.dumps({"schema": artifacts.MANIFEST_SCHEMA, "files": files}, indent=1) + "\n")
    return target


def build(summaries: dict, out: Path, *, labels: dict | None = None, hub: dict | None = None) -> Path:
    """Write `<out>/index.html`, `<out>/data/*.csv`, the card and `MANIFEST.json`; returns the index."""
    out = Path(out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    for name in DOWNLOADS:
        summaries[name].to_csv(out / "data" / f"{name}.csv", index=False, lineterminator="\n")
    card = out / "README.md"
    card.write_text(
        front_matter(summaries, hub) + "# DecisionLift\n\n"
        "Compare decision-model behaviour, predictive utility and measured feature-extraction cost. "
        "The downloadable tables identify the evaluation suite and measured coverage.\n\n"
        + _code_links(hub) +
        "Source datasets and model weights retain their publishers' licences.\n", encoding="utf-8", newline="\n")
    if labels is None:
        models = summaries["models"]
        field = "display_name" if "display_name" in models else "model"
        labels = dict(zip(models.component, models[field].fillna(models.component))) if field in models else {}
    attribution = ["", "## Dataset sources", "", "| Dataset | Pinned version | Terms listed by the upstream source |",
                   "| --- | --- | --- |"]
    for meta in summaries["_sources"].get("datasets", []):
        terms = meta.get("licence") or "Licence unverified"
        if meta.get("licence_source"):
            terms = f"[{terms}]({meta['licence_source']})"
        label = f"[{meta['name']}]({meta['source']})" if meta.get("source") else meta["name"]
        attribution.append(f"| {label} | {meta['revision']} | {terms} |")
    attribution.extend(["", "Each listed dataset keeps the terms of its upstream source; \"Licence unverified\" marks a "
                        "source whose terms the catalogue has not confirmed. Model weights keep their publishers' licences.",
                        "", "[Per-metric uncertainty with its sampling unit](data/metric_intervals.csv) · "
                        "[Paired model-versus-model differences](data/model_differences.csv)"])
    with card.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(attribution) + "\n")
    data = json.dumps(payload(summaries, labels or {}), sort_keys=True, allow_nan=False).replace("</", "<\\/")
    index = out / "index.html"
    index.write_text(PAGE.replace("__DATA__", data), encoding="utf-8", newline="\n")
    write_site_manifest(out)
    return index


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DecisionLift results</title>
<style>
:root { --bg:#ffffff; --fg:#1d2329; --muted:#5f6b76; --line:#d9e2e8; --panel:#f6f8fa; --accent:#2166ac; --front:#3d4248; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#14181c; --fg:#e4e8ec; --muted:#9aa5b0; --line:#2e363e; --panel:#1c2228; --accent:#6fa8dc; --front:#c9cdd2; }
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.45 "Source Sans 3","Segoe UI",Helvetica,Arial,sans-serif; }
header, main, footer { max-width:1100px; margin:0 auto; padding:0 20px; }
header { padding-top:28px; }
h1 { font-size:28px; margin:0 0 4px; } h2 { font-size:20px; margin:32px 0 6px; }
.muted { color:var(--muted); } .note { background:var(--panel); border:1px solid var(--line); padding:10px 14px; border-radius:6px; }
nav { display:flex; gap:6px; flex-wrap:wrap; margin:18px 0 6px; }
nav button { background:var(--panel); color:var(--fg); border:1px solid var(--line); border-radius:16px; padding:5px 14px; cursor:pointer; font:inherit; }
nav button.on { background:var(--accent); color:var(--bg); border-color:var(--accent); }
section { display:none; } section.on { display:block; }
svg { width:100%; height:auto; display:block; } svg text { fill:var(--fg); font-size:12px; }
svg .axis line, svg .axis path, svg .grid { stroke:var(--line); } svg .tick { fill:var(--muted); font-size:11px; }
table { border-collapse:collapse; width:100%; font-size:13px; } th, td { border-bottom:1px solid var(--line); padding:4px 8px; text-align:right; }
th:first-child, td:first-child { text-align:left; } th { position:sticky; top:0; background:var(--bg); }
th button { border:0; background:transparent; color:inherit; font:inherit; cursor:pointer; }
th[aria-sort="ascending"] button::after { content:" ↑"; }
th[aria-sort="descending"] button::after { content:" ↓"; }
.controls { display:flex; gap:14px; flex-wrap:wrap; align-items:center; margin:8px 0; }
select { background:var(--panel); color:var(--fg); border:1px solid var(--line); border-radius:4px; padding:3px 6px; font:inherit; }
.scroll { max-height:560px; overflow:auto; border:1px solid var(--line); border-radius:6px; }
.swatch { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; }
footer { padding:30px 20px 40px; font-size:13px; }
</style>
</head>
<body>
<header>
  <h1>DecisionLift results</h1>
  <div class="muted" id="subtitle"></div>
  <nav id="nav"></nav>
</header>
<main>
  <section id="leaderboard"><h2>Leaderboard</h2>
    <p class="muted">Primary utility measures the paired, headroom-normalised gain from adding decision features to the same predictor. Gains are averaged over the predictors selected for the headline score, then equally over datasets. Bars show 95% bootstrap intervals over datasets.</p>
    <div id="leaderboard-body"></div></section>
  <section id="profiles"><h2>Model profiles</h2>
    <div class="controls"><label>Model <select id="profile-model"></select></label></div>
    <p class="muted">Each strip shows every decision model on one axis (grey); the selected model is coloured. Arrows give the better direction.</p>
    <p class="muted" id="validity-note">Validity is the bounded meaning-following rate from the A2 answer-meaning swap: among swapped requests whose reversed meaning should visibly change the answer, the share whose answer moved closer to the reversed meaning than to the original answer (1 = follows the meaning, 0.5 = no preference, 0 = ignores the swap). The paper's unbounded meaning-following ratio (one minus the summed distance to the reversed meaning over the summed distance to the original answer; strongly negative when answers barely move) is shown beside it.</p>
    <div id="profile-body"></div>
    <h3>Paired differences</h3>
    <p class="muted">Selected model minus each other model on the datasets both completed; 95% percentile bootstrap intervals over datasets with one seed shared by every pair.</p>
    <div class="scroll" id="difference-body"></div></section>
  <section id="datasets"><h2>Per-dataset results</h2>
    <div class="controls"><label>Measure <select id="dataset-measure"></select></label></div>
    <div class="scroll" id="dataset-body"></div></section>
  <section id="pareto"><h2>Utility versus cost</h2>
    <div class="controls"><label>x <select id="pareto-x"></select></label><label>y <select id="pareto-y"></select></label></div>
    <p class="muted">The step line joins the Pareto front: models no other model beats on both axes in their better directions.</p>
    <div id="pareto-body"></div></section>
  <section id="behaviour"><h2>Behaviour versus utility</h2>
    <div class="controls"><label>Behaviour axis <select id="behaviour-x"></select></label><label>versus <select id="behaviour-y"></select></label></div>
    <div id="behaviour-body"></div></section>
</main>
<footer class="muted" id="footer"></footer>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const NS = "http://www.w3.org/2000/svg";
const label = c => D.labels[c] || c;
const color = c => D.colors[c] || "var(--accent)";
const fmt = (v, d = 3) => v === null || v === undefined ? "–" : Number(v).toFixed(d);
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
  const out = []; for (let t = Math.ceil(lo / m) * m; t <= hi + 1e-12; t += m) out.push(+t.toFixed(12));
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
const MEASURES = {};
function addMeasure(key, name, better, values, log) {
  const finite = Object.values(values).filter(Number.isFinite);
  MEASURES[key] = { key, name, better, values, log: !!log && finite.every(v => v > 0), has: finite.length > 0 };
}
(function () {
  const u = {}; D.leaderboard.forEach(r => { u[r.component] = r.utility; });
  addMeasure("utility", "Primary utility", "higher", u);
  const axes = {};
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
      columns.forEach(c => html("td", c.display ? c.display(r) : c.value(r), row));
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
    no_record: "no gate record"}[r.qualification] || "–");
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
  const W = 900, row = 24, top = 10, left = 190, right = 30, H = top + rows.length * row + 40;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Leaderboard" }, body);
  const [lo, hi] = extent([0, ...rows.flatMap(r => [r.ci_low ?? r.utility, r.ci_high ?? r.utility])]);
  const x = scale(lo, hi, left, W - right);
  ticks(lo, hi).forEach(t => { el("line", { x1: x(t), x2: x(t), y1: top, y2: H - 30, class: "grid" }, svg); el("text", { x: x(t), y: H - 12, "text-anchor": "middle", class: "tick" }, svg, t); });
  el("line", { x1: x(0), x2: x(0), y1: top, y2: H - 30, stroke: "var(--muted)" }, svg);
  rows.forEach((r, i) => {
    const y = top + i * row + row / 2;
    el("text", { x: left - 10, y: y + 4, "text-anchor": "end" }, svg, label(r.component));
    if (Number.isFinite(r.ci_low) && Number.isFinite(r.ci_high)) el("line", { x1: x(r.ci_low), x2: x(r.ci_high), y1: y, y2: y, stroke: "var(--front)" }, svg);
    const dot = el("circle", { cx: x(r.utility), cy: y, r: 5, fill: color(r.component) }, svg);
    el("title", {}, dot, `${label(r.component)}: ${fmt(r.utility, 4)} [${fmt(r.ci_low, 4)}, ${fmt(r.ci_high, 4)}], ${r.datasets} datasets`);
  });
  const measure = (name, key, digits) => ({name, value: r => r[key], display: r => fmt(r[key], digits)});
  sortableTable(body, rows, [
    {name: "Model", value: r => label(r.component)}, measure("Utility", "utility", 4),
    {name: "95% interval", value: r => r.ci_low, hint: "Sort by lower confidence bound",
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
  const body = document.getElementById("profile-body"); body.innerHTML = "";
  const model = document.getElementById("profile-model").value;
  const record = D.models.find(r => r.component === model);
  if (record) {
    const details = [record.provider, record.family, record.access, record.training].filter(Boolean);
    if (details.length) html("p", details.join(" · "), body);
    if (record.revision) html("p", "Revision " + record.revision, body);
    Object.entries(record).filter(([k, v]) => k.startsWith("gate_") && v !== "campaign_gate" && v !== "no_record")
      .forEach(([k, v]) => html("p", "Gate " + k.slice(5) + " · " +
        ({accepted: "independently verified", self_reported: "self-reported", not_accepted: "not accepted"}[v] || v), body));
  }
  const measures = Object.values(MEASURES).filter(m => m.has);
  const W = 900, row = 58, left = 230, right = 40, H = measures.length * row + 10;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Model profile" }, body);
  measures.forEach((m, i) => {
    const y = 10 + i * row + 22;
    const vals = Object.entries(m.values).filter(([, value]) => Number.isFinite(value));
    const measured = vals.map(([, value]) => value);
    const bounds = Object.fromEntries(D.behaviour.filter(r => r.axis === m.key && r.value !== null)
      .map(r => [r.component, [r.ci_low, r.ci_high]]));
    const domain = [...measured, ...Object.values(bounds).flat().filter(Number.isFinite)];
    const [lo, hi] = m.log ? [Math.min(...domain) / 1.3, Math.max(...domain) * 1.3] : extent(domain);
    const x = scale(lo, hi, left, W - right, m.log);
    const ci = bounds[model];
    if (ci && ci.every(Number.isFinite)) {
      const interval = el("line", { x1: x(ci[0]), x2: x(ci[1]), y1: y, y2: y,
        stroke: color(model), "stroke-width": 3 }, svg);
      el("title", {}, interval, "Dataset bootstrap interval: " + fmt(ci[0], 4) + " to " + fmt(ci[1], 4));
    }
    const arrow = m.better === "higher" ? "→ better" : "← better";
    el("text", { x: 0, y: y - 4 }, svg, m.name);
    el("text", { x: 0, y: y + 12, class: "tick" }, svg, arrow + (m.log ? " (log)" : ""));
    el("line", { x1: left, x2: W - right, y1: y, y2: y, class: "grid" }, svg);
    vals.forEach(([c, v]) => { if (c !== model) el("title", {}, el("circle", { cx: x(v), cy: y, r: 4, fill: "var(--muted)", opacity: 0.45 }, svg), `${label(c)}: ${fmt(v, 4)}`); });
    const mine = m.values[model];
    if (Number.isFinite(mine)) {
      el("circle", { cx: x(mine), cy: y, r: 7, fill: color(model), stroke: "var(--bg)", "stroke-width": 1.5 }, svg);
      const rank = 1 + measured.filter(v => m.better === "higher" ? v > mine : v < mine).length;
      el("text", { x: x(mine), y: y - 12, "text-anchor": "middle" }, svg, `${fmt(mine, m.log ? 0 : 3)} (rank ${rank}/${measured.length})`);
    } else {
      const part = D.behaviour.find(r => r.axis === m.key && r.component === model && r.status === "partial");
      el("text", { x: W - right, y: y - 8, "text-anchor": "end", class: "tick" }, svg, part && Number.isFinite(part.observed_value)
        ? `partial: observed ${fmt(part.observed_value, 3)} on ${part.datasets} of ${part.expected_datasets} datasets (unranked)`
        : "not measured for this model");
    }
    const companion = D.behaviour.find(r => r.axis === m.key && r.component === model && r.companion_metric);
    if (companion && Number.isFinite(companion.companion_value))
      el("text", { x: W - right, y: y + 18, "text-anchor": "end", class: "tick" }, svg,
        `${companion.companion_label || companion.companion_metric}: ${fmt(companion.companion_value, 3)}`);
  });
  const diffBody = document.getElementById("difference-body"); diffBody.innerHTML = "";
  const diffs = (D.model_differences || []).filter(r => r.component_a === model || r.component_b === model).map(r => {
    const flip = r.component_b === model;
    return { measure: r.measure, other: flip ? r.component_a : r.component_b, better: r.better, datasets: r.datasets,
      difference: flip ? -r.difference : r.difference, low: flip ? -r.ci_high : r.ci_low, high: flip ? -r.ci_low : r.ci_high };
  });
  if (!diffs.length) note(diffBody, "No paired comparison: this model has no complete measurement shared with another model.");
  else sortableTable(diffBody, diffs, [
    {name: "Measure", value: r => MEASURES[r.measure] ? MEASURES[r.measure].name : r.measure},
    {name: "Other model", value: r => label(r.other)},
    {name: "Difference", value: r => r.difference, display: r => fmt(r.difference, 4)},
    {name: "95% interval", value: r => r.low, display: r => `[${fmt(r.low, 4)}, ${fmt(r.high, 4)}]`},
    {name: "Better", value: r => r.better}, {name: "Datasets", value: r => r.datasets}
  ], 0, true);
  const missing = Object.values(MEASURES).filter(m => !m.has).map(m => m.name);
  if (missing.length) html("p", "Not yet measured: " + missing.join(", ") + ".", body, "muted");
}

// -- per-dataset table -------------------------------------------------------------------
function drawDatasets() {
  const body = document.getElementById("dataset-body"); body.innerHTML = "";
  const measure = document.getElementById("dataset-measure").value;
  const rows = D.site_per_dataset.filter(r => r.measure === measure);
  if (!rows.length) { note(body, "Not yet measured."); return; }
  const models = [...new Set(rows.map(r => r.component))].sort((a, b) => label(a).localeCompare(label(b)));
  const datasets = [...new Set(rows.map(r => r.dataset))].sort();
  const cell = {}; rows.forEach(r => { cell[r.dataset + "|" + r.component] = r.value; });
  sortableTable(body, datasets, [
    {name: "Dataset", value: d => d},
    ...models.map(m => ({name: label(m), value: d => cell[d + "|" + m], display: d => fmt(cell[d + "|" + m], 4)}))
  ], 0, true);
}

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
  const W = 900, H = 520, l = 70, r = 30, t = 20, b = 50;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${Y.name} versus ${X.name}` }, body);
  const [x0, x1] = X.log ? [Math.min(...pts.map(p => p.x)) / 1.3, Math.max(...pts.map(p => p.x)) * 1.3] : extent(pts.map(p => p.x));
  const [y0, y1] = Y.log ? [Math.min(...pts.map(p => p.y)) / 1.3, Math.max(...pts.map(p => p.y)) * 1.3] : extent(pts.map(p => p.y), 0.08);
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
  const xt = axisTicks(x0, x1, X.log);
  xt.forEach(v => { el("line", { x1: x(v), x2: x(v), y1: t, y2: H - b, class: "grid" }, svg); el("text", { x: x(v), y: H - b + 16, "text-anchor": "middle", class: "tick" }, svg, v); });
  axisTicks(y0, y1, Y.log).forEach(v => { el("line", { x1: l, x2: W - r, y1: y(v), y2: y(v), class: "grid" }, svg); el("text", { x: l - 6, y: y(v) + 4, "text-anchor": "end", class: "tick" }, svg, v); });
  el("text", { x: (l + W - r) / 2, y: H - 10, "text-anchor": "middle" }, svg, `${X.name} (${X.better} is better${X.log ? ", log" : ""})`);
  el("text", { x: 14, y: (t + H - b) / 2, "text-anchor": "middle", transform: `rotate(-90 14 ${(t + H - b) / 2})` }, svg, `${Y.name} (${Y.better} is better${Y.log ? ", log" : ""})`);
  if (front) {
    const sx = X.better === "higher" ? -1 : 1, sy = Y.better === "higher" ? 1 : -1;
    const keep = pts.filter(p => !pts.some(q => sx * q.x <= sx * p.x && sy * q.y >= sy * p.y && (q.x !== p.x || q.y !== p.y)));
    keep.sort((a, b) => sx * a.x - sx * b.x);
    let d = ""; keep.forEach((p, i) => { d += i === 0 ? `M${x(p.x)},${y(p.y)}` : `H${x(p.x)}V${y(p.y)}`; });
    el("path", { d, fill: "none", stroke: "var(--front)", "stroke-width": 1.2 }, svg);
  }
  pts.forEach(p => {
    const g = el("g", {}, svg);
    el("circle", { cx: x(p.x), cy: y(p.y), r: 6, fill: color(p.c) }, g);
    el("text", { x: x(p.x) + 8, y: y(p.y) - 6, class: "tick" }, g, label(p.c));
    el("title", {}, g, `${label(p.c)}: ${X.name} ${fmt(p.x, 4)}, ${Y.name} ${fmt(p.y, 4)}`);
  });
}

// -- wiring ------------------------------------------------------------------------------
function options(id, keys, value) {
  const s = document.getElementById(id);
  keys.forEach(k => { const o = html("option", MEASURES[k] ? MEASURES[k].name + (MEASURES[k].has ? "" : " (not yet measured)") : k, s); o.value = k; });
  s.value = value; return s;
}
const VIEWS = [["leaderboard", "Leaderboard", drawLeaderboard], ["profiles", "Model profiles", drawProfile],
  ["datasets", "Per dataset", drawDatasets], ["pareto", "Utility vs cost", () => scatter("pareto-body", px.value, py.value, true)],
  ["behaviour", "Behaviour vs utility", () => scatter("behaviour-body", bx.value, by.value, false)]];
const keys = Object.keys(MEASURES);
const firstMeasured = (list, fallback) => list.find(k => MEASURES[k] && MEASURES[k].has) || fallback;
const px = options("pareto-x", keys, "cost");
const py = options("pareto-y", keys, firstMeasured(["utility", "stability", "calibration", "validity"], "utility"));
const behaviourKeys = keys.filter(k => !["utility", "cost"].includes(k));
const bx = options("behaviour-x", behaviourKeys, firstMeasured(behaviourKeys, behaviourKeys[0]));
const by = options("behaviour-y", keys, firstMeasured(["utility", "cost"], "utility"));
const pm = document.getElementById("profile-model");
COMPONENTS.forEach(c => { const o = html("option", label(c), pm); o.value = c; });
const ds = document.getElementById("dataset-measure");
[...new Set(D.site_per_dataset.map(r => r.measure))].forEach(m => { const o = html("option", MEASURES[m] ? MEASURES[m].name : m, ds); o.value = m; });
const nav = document.getElementById("nav");
function show(id) {
  VIEWS.forEach(([v, , draw]) => { document.getElementById(v).classList.toggle("on", v === id); if (v === id) draw(); });
  [...nav.children].forEach(b => b.classList.toggle("on", b.dataset.view === id));
}
VIEWS.forEach(([id, name]) => { const b = html("button", name, nav); b.dataset.view = id; b.addEventListener("click", () => { show(id); history.replaceState(null, "", "#" + id); }); });
[px, py].forEach(s => s.addEventListener("change", () => show("pareto")));
[bx, by].forEach(s => s.addEventListener("change", () => show("behaviour")));
pm.addEventListener("change", () => show("profiles"));
ds.addEventListener("change", () => show("datasets"));
document.getElementById("subtitle").textContent = `Suite ${D.suite} (version ${D.suite_version}) · ${D.records} score records · headline aggregate ${D.headline.status.replaceAll("_", " ")} · headline predictors ${D.headline.strong_predictors.map(p => D.predictor_labels[p] || p).join(", ")} (${(D.headline.strong_predictor_rule || "not configured").replaceAll("_", " ")})`;
document.getElementById("footer").innerHTML = "Built from the DecisionLift summary tables (<code>decisionlift report --site</code>). Download the tables: " +
  ["leaderboard", "behaviour", "cost", "predictor_matrix", "site_per_dataset", "models", "paired_gains", "rank_agreement", "metric_intervals", "model_differences"].map(n => `<a href="data/${n}.csv">${n}.csv</a>`).join(" · ") + ". No composite score: utility, behaviour and cost are separate axes.";
const requested = location.hash.slice(1);
const defaultView = MEASURES.utility.has ? "leaderboard" : "profiles";
show(VIEWS.some(([id]) => id === requested) ? requested : defaultView);
</script>
</body>
</html>
"""
