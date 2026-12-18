const byId = id => document.getElementById(id);
const finite = Number.isFinite;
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
  setState({sort:key,asc:state.sort===key ? !state.asc : lower});
}
function relativeGains(rows,roster) {
  const pool=new Set(roster), blocks=new Map();
  for(const r of rows){
    if(!pool.has(r.component))continue;
    const key=JSON.stringify([r.dataset,r.predictor]);
    if(!blocks.has(key))blocks.set(key,[]);
    blocks.get(key).push(r);
  }
  const values=new Map();
  for(const block of blocks.values()){
    if(pool.size<2 || block.length!==pool.size || new Set(block.map(r=>r.component)).size!==pool.size ||
       block.some(r=>!finite(r.gain)||!finite(r.raw_gain)||!finite(r.baseline)||r.baseline!==block[0].baseline))continue;
    const gains=block.map(r=>r.raw_gain);
    const lo=Math.min(...gains),hi=Math.max(...gains);
    if(hi>lo)for(const r of block)values.set(r,(r.raw_gain-lo)/(hi-lo));
  }
  return rows.map(r=>({...r,relative:values.get(r)??null}));
}
const ranked=D.leaderboard.filter(r=>finite(r.utility)).map(r=>r.component);
const sensitivity=D.paired_gains.every(r=>Object.hasOwn(r,"relative"))?D.paired_gains:relativeGains(D.paired_gains,ranked);
