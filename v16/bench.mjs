// One worker per variant and pass. Independent prompts, no prefix cache.
// TTFT includes tokenization, draft sync and first-token choice. Output-rate
// denominator excludes TTFT. Preserve all measurements including first use.
import {worker,render} from '../v13/engine.mjs';
import {prompts} from './prompts.mjs';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import assert from 'node:assert/strict';
const cases=(process.env.CASES||'code,zh,svg,table').split(',');
const variants=(process.env.VARIANTS||'v15,3,4,6').split(',');
const rounds=Number(process.env.ROUNDS||2),limit=Number(process.env.LIMIT||65);
const seen=new Map();
assert(variants.every(v=>['v15','3','4','6'].includes(v)));
assert(cases.every(k=>Object.hasOwn(prompts,k))&&Number.isInteger(rounds)&&rounds>=1&&limit>1);
function cpu(){
 const times=fs.readFileSync('/proc/stat','utf8').split('\n')[0].trim().split(/\s+/).slice(1,9).map(Number);
 return [times[7],times.reduce((a,b)=>a+b)];
}
for(let r=1;r<=rounds;r++){
 const order=r%2?variants:[...variants].reverse();
 for (const variant of order){
  process.env.LAMQ_ENGINE=variant==='v15'?'v15':'v16';
  process.env.V16_TIER=variant==='v15'?'3':variant;
  const start=performance.now();
  const w=worker();
  try{
   await w.ready;
   const load=(performance.now()-start)/1000;
   for(const task of cases){
    const raw=render([{role:'user',content:prompts[task]}]);
    const before=cpu(),z=await w.run({raw,limit}),after=cpu();
    assert(z.cached===0&&z.thought===0&&z.ids.length===z.output-z.ended&&(z.output===limit||z.ended));
    const hash=createHash('sha256').update(JSON.stringify([z.ids,z.ended])).digest('hex');
    if(!seen.has(task))seen.set(task,hash);
    const status=fs.readFileSync('/proc/'+w.pid+'/status','utf8');
    const kb=k=>Number(status.match(new RegExp(k+':\\s+(\\d+)'))[1])/1048576;
    console.log(JSON.stringify({r,variant,task,limit,load,input:z.input,out:z.output,ended:z.ended,ttft:z.ttft,
     pp:z.input/z.ttft,tg:z.tps,wall:z.wall,peak:z.rssGiB,rss:kb('VmRSS'),anon:kb('RssAnon'),
     accept:z.ok,offers:z.total,steal:(after[0]-before[0])/(after[1]-before[1]),hash,match:seen.get(task)===hash}));
   }
  }finally{assert.equal(await w.close(),0)}
 }
}
