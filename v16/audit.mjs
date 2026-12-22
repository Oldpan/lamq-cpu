// Check the internal consistency of the recorded results without weights.
import fs from 'node:fs';
import assert from 'node:assert/strict';
const read=name=>fs.readFileSync(new URL(name,import.meta.url),'utf8');
const rows=name=>read('results/'+name+'.jsonl').trim().split('\n').map(line=>JSON.parse(line));
const traces=rows('trace');
assert.deepEqual(traces.map(x=>x.variant),['v15','3','4','6']);
for(const x of traces){
 assert.equal(x.logits,x.rows*248320);
 assert.deepEqual(x.counts,[17,17,17,17]);
 assert.equal(x.rows_hash,traces[0].rows_hash);
 assert.equal(x.ids_hash,traces[0].ids_hash);
 assert.deepEqual(x.unequal,[]);
}
const same=new Map();
for(const [name,variants,passes] of [
 ['speed',['v15','3','4','6'],2],['control',['v15','3'],2],
 ['profile15-speed',['v15'],1],['profile16-speed',['3','4','6'],1]
]){
 const expected=[];
 for(let r=1;r<=passes;r++){
  for(const variant of (r===1?variants:[...variants].reverse())){
   for(const task of traces[0].cases)expected.push([r,variant,task]);
  }
 }
 const log=rows(name);
 assert.deepEqual(log.map(x=>[x.r,x.variant,x.task]),expected);
 for(const x of log){
  assert.equal(x.out,x.limit);
  assert(x.match&&x.accept<=x.offers&&x.wall>x.ttft&&x.ttft>0);
  assert(Math.abs(x.tg-(x.out-1)/(x.wall-x.ttft))<1e-7);
  const key=x.task+'/'+x.limit;
  if(!same.has(key))same.set(key,x.hash);
  assert.equal(x.hash,same.get(key));
 }
 if(name.startsWith('profile')){
  const events=rows(name.split('-')[0]);
  assert.equal(events.length,log.length);
  events.forEach((x,i)=>{
   assert.equal(x.output,log[i].out);
   assert.equal(x.input,log[i].input);
   assert(Math.abs(x.wall-log[i].wall)<1e-4);
   assert(x.tg_stage.staged_groups<=x.tg_stage.cold_groups);
  });
 }
}
const manifest=JSON.parse(read('sample.json'));
const ids=Object.entries(manifest).flatMap(([k,v])=>v.map(id=>[k,id]));
const early=rows('eval'),extended=rows('extended');
for(const sample of [early,extended]){
 assert.deepEqual(sample.map(x=>[x.suite,x.id]),ids);
 for(const x of sample){
  assert((!x.correct||x.parsed)&&x.out<=x.limit&&(x.ended||x.out===x.limit));
 }
}
for(const [i,x] of extended.entries()){
 const q=early[i];
 if(q.ended)assert.deepEqual(x,{...q,reused:true});
 else{
  assert.equal(x.reused,false);
  assert.equal(x.prefixMatch,true);
  assert.equal(q.input,x.input);
  assert.equal(x.limit,x.suite==='math500'?512:256);
 }
}
console.log('Verified trace hashes, paired runs, profile ordering, sample IDs and capped-response prefixes.');
