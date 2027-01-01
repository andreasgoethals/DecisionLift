// The same matched cells as Findings, without collapsing different tasks or predictors.
function gainMap(box){
  const cells=selectedComplements(D.complements||[],state.aggregate);
  const presets=[
    ["B1","Structured inputs"],["B2","With frozen E5-small"],["B3","With fine-tuned E5-small"]
  ].filter(([key])=>cells.some(r=>r.evaluation===key));
  if(!presets.length)return;
  const key=loadLabel("outcome",presets.map(([k])=>k),presets.at(-1)[0]);
  const subset=loadLabel("subset",["all","regression","classification"],"all");
  const pool=cells.filter(r=>r.evaluation===key&&finite(r.change));
  const options=distinct(pool.map(r=>r.predictor));
  const predictor=loadLabel("predictor",options,"all");
  const rows=pool.filter(r=>(predictor==="all"||predictor===r.predictor)&&
    (subset==="all"||(subset==="regression")===(r.metric==="r2")));
  // Findings reuses this map when a release has no embedding baselines.
  const follow=values=>page==="gains"?setState(values):goTo("gains",values);
  const title=heading(box,"Matched comparisons","Where do the answers still improve the score?",
    "All baselines include structured columns and text availability. Select the text information the predictor already has. Each cell shows the change after adding decision features, taking the "+cells[0].aggregate+" across "+cells[0].models+" models.");
  const filter=node(box,"controls map-tools");
  choose(filter,"gain-baseline","Baseline",presets,key,outcome=>setState({outcome}));
  choose(filter,"gain-learner","Predictor",[["all","All predictors"],...entries(options,learner)],predictor,predictor=>setState({predictor}));
  choose(filter,"gain-sort","Order datasets by",[["gain","Largest mean gain"],["loss","Smallest mean gain"],["name","Dataset name"]],
    loadLabel("sort",["gain","loss","name"]),sort=>setState({sort}));
  modelReducer(filter,D.complements,cells[0].aggregate);
  segment(filter,"Task family",[["all","All tasks"],["classification","Classification"],["regression","Regression"]],subset,subset=>setState({subset}));
  if(!rows.length){html("p","No comparisons for these tasks.",box,"note");return;}
  exportRows(title,rows,"gain-map");
  const lists=node(box,"gain-lists");
  for(const reg of [false,true]){
    const section=rows.filter(r=>(r.metric==="r2")===reg);
    if(!section.length)continue;
    const scores=gainBreakdown(section),unit=reg?"R²":"AUC",width=Math.max(.001,...section.map(r=>Math.abs(r.change)));
    const pane=node(lists,"gain-pane");
    const cap=node(pane,"gain-cap");
    html("b",reg?"Regression":"Classification",cap);
    html("strong",delta(reg?scores.r2:scores.auc,4)+" "+unit+" on average",cap);
    const tasks=distinct(section.map(r=>r.dataset));
    const metrics=tasks.map(id=>{
      const points=section.filter(r=>r.dataset===id);
      return {id,points,avg:mean(points.map(r=>r.change))};
    });
    metrics.sort((a,b)=>state.sort==="name"?dataName(a.id).localeCompare(dataName(b.id)):(a.avg-b.avg)*(state.sort==="loss"?1:-1));
    const ps=options.filter(p=>section.some(r=>r.predictor===p));
    pane.style.setProperty("--ps",ps.length);
    const header=node(pane,"gain-keys");
    html("span","Change in "+unit,header);
    for(const id of ps)html("span",learner(id).replace("Linear/logistic","Linear"),header).title=learner(id);
    for(const item of metrics){
      const row=node(pane,"gain-cell-row");
      html("span",dataName(item.id),row);
      for(const p of ps){
        const point=item.points.find(r=>r.predictor===p);
        if(!point){html("span","—",row);continue;}
        const {baseline,change,augmented:score}=point;
        const cell=button(row,undefined,()=>follow({data:item.id,mode:key==="B1"?"paired":"context",predictor:p,sort:""}),"gain-cell");
        html("small",learner(p),cell);
        html("b",delta(change,4),cell);
        const summary=dataName(item.id)+" · "+learner(p)+" · "+taskMetric(meta.get(item.id)?.task)+" "+
          ordinary(baseline)+" → "+ordinary(score)+" ("+delta(change,4)+") · Inspect model scores";
        cell.title=summary;cell.setAttribute("aria-label",summary);
        const ink=change<0?"var(--rust)":"var(--accent)";
        cell.style.background="color-mix(in srgb,"+ink+" "+(4+Math.abs(change)*30/width)+"%,var(--paper))";
      }
    }
    const note=node(pane,"gain-counts");
    html("span",scores.higher+" higher",note);
    html("span",scores.tied+" within ±0.001",note);
    html("span",scores.lower+" lower",note);
  }
  html("p","Teal means a gain and orange means a loss. Colour intensity scales separately for AUC and R². Each average weights predictors equally within a dataset and then datasets equally. Choose any value for individual models.",box,"fine");
  button(box,"Compare inputs on the same predictor →",()=>follow({mode:"averages",family:subset,predictor}),"link");
}
