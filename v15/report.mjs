import fs from 'node:fs';
import assert from 'node:assert/strict';
import * as fixtures from './dialogue.mjs';
const runs=process.argv.slice(2).map(path=>fs.readFileSync(path,'utf8').trim().split('\n').map(JSON.parse));
assert(runs.length>=2,'provide at least two JSONL files');
const {questions}=runs[0][0].question===fixtures.technical.questions[0]?fixtures.technical:fixtures;
const all=runs.flat();
const sum=(r,fn)=>r.reduce((s,x)=>s+fn(x),0);
function stats(r){
 const n=r.length;
 const series=f=>r.map(f).sort((a,b)=>a-b);
 const median=f=>{const a=series(f);return (a[Math.floor((n-1)/2)]+a[Math.floor(n/2)])/2};
 const times=series(x=>x.client_s), input=sum(r,x=>x.input),cached=sum(r,x=>x.cached);
 const decode=sum(r,x=>x.output-1),elapsed=sum(r,x=>x.wall-x.ttft);
 const d={n,client_p50:median(x=>x.client_s),client_p95:times[Math.ceil(.95*n)-1],
   min:times[0],max:times.at(-1),within_1_3:r.filter(x=>x.client_s>=1&&x.client_s<=3).length,
   le3:r.filter(x=>x.client_s<=3).length,engine_p50:median(x=>x.ttft),visible_p50:median(x=>x.visible),
   input,cached,hit_pct:100*cached/input,new_tokens:input-cached,decode,decode_s:elapsed,tps:decode/elapsed,
   peak_GiB:Math.max(...r.map(x=>x.rssGiB)),end_to_end_s:sum(r,x=>x.total_s),steal_p50:median(x=>x.vm_steal_pct)};
 return Object.fromEntries(Object.entries(d).map(([k,v])=>[k,+v.toFixed(4)]));
}
for(const r of runs){
 assert.equal(r.length,questions.length);
 assert.equal(r[0].cached,r[0].preload?.tokens??0);
 assert.deepEqual(r[0].hw,runs[0][0].hw);
 for(const [i,x] of r.entries()){
  const ref=runs[0][i];
  assert(x.model===r[0].model&&x.run===r[0].run&&x.question===questions[i]&&x.turn===i+1);
  assert(x.client_s>0&&x.client_s<=x.total_s&&x.ttft>0&&x.ttft<=x.wall);
  assert(x.cached>=0&&x.input>=x.cached&&x.thought===0);
  assert(x.output>0&&x.rssGiB>0);
  for(const k of ['prompt','input','ids','ended','output','text','reason'])assert.equal(x[k],ref[k],x.run+' #'+x.turn+' '+k);
 }
 console.log(r[0].run,'first / followups',r[0].client_s,stats(r.slice(1)));
}
for(const id of ['v14','v15']){
 const r=all.filter(x=>x.model===id);
 assert(r.length>0&&r.length*2===all.length);
 console.log(id,'all',stats(r));
 console.log(id,'followups',stats(r.filter(x=>x.turn>1)));
}
console.log('PASS: identical rendered prompts, visible token IDs, answers, output counts and stop reasons.');
