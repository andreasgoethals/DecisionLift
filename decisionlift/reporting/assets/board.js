// Only the checked summary tables supply values. Filters never refit or reweight a score.
const board = {key:"name", ascending:true};
const byId = id => document.getElementById(id);
function drawComparison() {
  const container = byId("comparison-body");
  container.replaceChildren();
  const query = byId("find").value.toLowerCase().trim(), filter = byId("coverage").value;
  const verified = new Map(D.leaderboard.map(r=>[r.component,r]));
  const perAxis = new Map(D.behaviour.map(r=>[r.component+"|"+r.axis,r]));
  const hasMeasure = c => Object.keys(MEASURES).some(k=>
    Number.isFinite(MEASURES[k].values[c]) || Number.isFinite(perAxis.get(c+"|"+k)?.observed_value));
  const all = COMPONENTS.filter(hasMeasure);
  const columns = [
    ["name","Decision model"], ["validity","Meaning ↑"], ["stability","Wording Δ ↓"],
    ["calibration","Calibration error ↓"], ["cost","GPU s / 1k ↓"], ["utility","Utility ↑"]
  ].filter(([key])=>key==="name" || MEASURES[key]);
  const value = (c,k)=>k==="name" ? label(c) : MEASURES[k].values[c];
  const rows = all.filter(c=>(label(c)+" "+c).toLowerCase().includes(query) &&
    (filter==="all" || (filter==="utility" ? Number.isFinite(value(c,"utility")) :
      perAxis.get(c+"|validity")?.status===filter)));
  rows.sort((a,b)=>{
    const av=value(a,board.key), bv=value(b,board.key);
    if(board.key!=="name" && (!Number.isFinite(av)||!Number.isFinite(bv)))
      return Number(Number.isFinite(bv))-Number(Number.isFinite(av)) || label(a).localeCompare(label(b));
    const diff = board.key==="name" ? av.localeCompare(bv) : av-bv;
    return (board.ascending ? diff : -diff) || label(a).localeCompare(label(b));
  });
  byId("match-count").textContent=rows.length+" of "+all.length+" measured models";
  if (!rows.length) {note(container,"No measured models match these filters.");return;}
  const table=html("table",undefined,container);
  table.setAttribute("aria-label","Decision model comparison");
  const tr=html("tr",undefined,html("thead",undefined,table));
  const scales={};
  for (const [k,title] of columns) {
    const th=html("th",undefined,tr), btn=html("button",title,th);
    th.setAttribute("aria-sort",board.key===k ? (board.ascending ? "ascending":"descending"):"none");
    if (k!=="name") {
      const m=MEASURES[k];
      btn.title=m.name;
      if(k==="cost" && D.cost_metric!=="gpu_seconds_per_1000_requests") btn.textContent=m.name;
      const values=Object.values(m.values).filter(Number.isFinite);
      scales[k]=[Math.min(0,...values), Math.max(k==="validity"?1:0,...values)];
      btn.disabled=!m.has;
    }
    btn.onclick=()=>{
      board.ascending=board.key===k ? !board.ascending : (k==="name"||MEASURES[k].better==="lower");
      board.key=k;
      drawComparison();
      container.querySelector("th:not([aria-sort=none]) button")?.focus({preventScroll:true});
    };
  }
  const tbody=html("tbody",undefined,table);
  for (const c of rows) {
    const row=html("tr",undefined,tbody);
    for (const [k] of columns) {
      const td=html("td",undefined,row);
      if(k==="name"){
        const link=html("button",undefined,td,"link");
        html("span",undefined,link,"swatch").style.background=color(c);
        link.append(document.createTextNode(label(c)));
        link.onclick=()=>{pm.value=c;nav.querySelector('[data-view="profiles"]').click();};
        continue;
      }
      const r=perAxis.get(c+"|"+k), v=value(c,k);
      if(!Number.isFinite(v)) {
        td.className="partial";
        const pending = verified.get(c)?.score_review==="pending_review";
        td.textContent=r?.status==="partial" ? "Partial · "+r.datasets+"/"+r.expected_datasets :
          k==="utility" ? (pending?"In review":"Pending") : "–";
        continue;
      }
      const cell=html("span",fmt(v,k==="cost"?1:k==="utility"?4:3),td,"cell"+(v<0?" loss":""));
      const [lo,hi]=scales[k], bar=html("i",undefined,cell);
      bar.style.left=(100*(Math.min(0,v)-lo)/(hi-lo||1))+"%";
      bar.style.width=(100*Math.abs(v)/(hi-lo||1))+"%";
      const info=k==="utility" ? verified.get(c):r;
      if(info) td.title=(info.datasets??"–")+" datasets"+(Number.isFinite(info.ci_low)&&Number.isFinite(info.ci_high) ?
        " · interval ["+fmt(info.ci_low)+", "+fmt(info.ci_high)+"]":"");
    }
  }
}
byId("find").addEventListener("input",drawComparison);
byId("coverage").addEventListener("change",drawComparison);
