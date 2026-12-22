// Independent greedy requests. No tools, no generated code execution.
// Append completed metadata with no prompt text, reference answer or response.
import fs from 'node:fs';
import {worker,render} from '../v13/engine.mjs';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
const file=new URL('./local/questions.json',import.meta.url);
const items=JSON.parse(fs.readFileSync(file,'utf8'));
const output=process.argv[2];
const prior=process.argv[3]?fs.readFileSync(process.argv[3],'utf8').trim().split('\n').map(x=>JSON.parse(x)):null;
if(prior){
 assert.equal(prior.length,items.length);
 for(const [i,q] of items.entries()){
  assert.equal(prior[i].suite,q.suite);assert.equal(prior[i].id,q.id);
  assert.equal(prior[i].limit,q.suite==='math500'?192:24);
 }
}
const fingerprint=(ids,ended)=>createHash('sha256').update(JSON.stringify([ids,ended])).digest('hex');
assert(output,'Specify a new output .jsonl path');
process.env.LAMQ_ENGINE??='v16';
process.env.V16_TIER??='3';
const fd=fs.openSync(output,'wx');
const w=worker();
const deadline=performance.now()+8*3600e3;
try{
 await w.ready;
 for(const [i,q] of items.entries()){
  // Replay all capped answers, including the ones already scored as correct.
  // The extended pass cannot select on correctness or see the prior text.
  const first=prior?.[i];
  if(first?.ended){
   fs.writeSync(fd,JSON.stringify({...first,reused:true})+'\n');
   continue;
  }
  if(performance.now()>deadline-120e3)break;
  const math=q.suite==='math500';
  const system=math?'Use concise reasoning. Put the final result in a box.':'Give only the answer line in the requested format, without explanation.';
  const raw=render([{role:'system',content:system},{role:'user',content:q.text}]);
  const limit=first?(math?512:256):(math?192:24);
  const z=await w.run({raw,limit,seed:-1,cache:0});
  const pattern=math?/\\boxed\{\s*([+-]?\d[\d,]*)\s*\}/g:/^\s*\**(?:final\s+)?answer\**\s*:\s*\**\(?([A-J])\b/gim;
  const got=Array.from(z.text.matchAll(pattern)).at(-1)?.[1];
  const correct=got!=null&&(math?BigInt(got.replaceAll(',',''))===BigInt(q.answer):got.toUpperCase()===q.answer);
  const row={suite:q.suite,id:q.id,limit,correct,parsed:got!=null,ended:z.ended,input:z.input,out:z.output,
   ttft:z.ttft,wall:z.wall,peak:z.rssGiB,accept:z.ok,offers:z.total,
   hash:fingerprint(z.ids,z.ended)};
  if(first){
   row.reused=false;
   row.prefixMatch=first.hash===fingerprint(z.ids.slice(0,first.out),0);
  }
  fs.writeSync(fd,JSON.stringify(row)+'\n');
 }
}finally{fs.closeSync(fd);assert.equal(await w.close(),0)}
