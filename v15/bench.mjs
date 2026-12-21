// Run from the repository root. Output JSON Lines, one row per HTTP turn.
import fs from 'node:fs';
import os from 'node:os';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {worker} from '../v13/engine.mjs';
import {listen,preloadSystem} from '../v13/adapter.mjs';
import * as fixtures from './dialogue.mjs';
const {questions,system}=process.argv.includes('--technical')?fixtures.technical:fixtures;

const model=process.env.LAMQ_ENGINE, run=process.argv[2]||model;
assert(['v14','v15'].includes(model));
const hash=x=>createHash('sha256').update(x).digest('hex');
const hw={cpu:os.cpus()[0].model,cpus:os.availableParallelism(),kernel:os.release(),
          memGiB:os.totalmem()/2**30,node:process.version};
const cpu=()=>{
 const a=fs.readFileSync('/proc/stat','utf8').split('\n')[0].trim().split(/\s+/).slice(1,9).map(Number);
 return [a[7],a.reduce((v,w)=>v+w,0)];
};
const rss=pid=>Number(fs.readFileSync('/proc/'+pid+'/status','utf8').match(/^VmRSS:\s+(\d+)/m)?.[1])/1048576;
const messages=[{role:'system',content:system}];
const t0=performance.now();
const w=worker();
await w.ready;
const init_s=(performance.now()-t0)/1000;
const preload=process.argv.includes('--preload')?await preloadSystem(w,system,'travel'):undefined;
let result=null, prompt='';
const capture={...w,async run(args){
 assert(!result,'unexpected format retry');
 prompt=hash(args.raw);
 return result=await w.run(args);
}};
const srv=await listen(capture);
try{
 for(const [i,question] of questions.entries()){
  messages.push({role:'user',content:question});
  const body=JSON.stringify({model:'lamq-stock',stream:true,messages,cache_session:'travel',
    stream_options:{include_usage:true},temperature:0,max_tokens:64});
  result=null;
  const before=cpu(),start=performance.now();
  const res=await fetch(srv.baseUrl+'/chat/completions',{method:'POST',headers:{'content-type':'application/json'},body});
  if(!res.ok)throw Error(await res.text());
  let client_s=null,parts=0,text='',buf='',ended=false,usage,reason;
  const decoder=new TextDecoder();
  for await(const chunk of res.body){
   buf+=decoder.decode(chunk,{stream:true});
   for(;;){
    const split=buf.indexOf('\n\n');
    if(split<0)break;
    const line=buf.slice(0,split);buf=buf.slice(split+2);
    if(line==='data: [DONE]'){ended=true;continue}
    assert(line.startsWith('data: '));
    const r=JSON.parse(line.slice(6));if(r.error)throw Error(r.error.message);
    if(r.usage)usage=r.usage;
    const choice=r.choices[0],delta=choice?.delta?.content;
    if(choice?.finish_reason)reason=choice.finish_reason;
    if(delta){
     if(client_s===null&&delta.trim())client_s=(performance.now()-start)/1000;
     text+=delta;parts++;
    }
   }
  }
  const total_s=(performance.now()-start)/1000,after=cpu();
  assert(ended&&client_s!==null&&reason&&buf==='');
  assert.equal(text,result.text);
  assert.equal(usage.prompt_tokens_details.cached_tokens,result.cached);
  assert.equal(usage.completion_tokens,result.output);
  assert.equal(result.thought,0);
  const {ids,...metrics}=result;
  console.log(JSON.stringify({run,model,turn:i+1,question,prompt,ids:hash(JSON.stringify(ids)),...metrics,
   parts,reason,client_s,total_s,worker_rss_GiB:rss(w.pid),node_rss_GiB:rss(process.pid),
   vm_steal_pct:100*(after[0]-before[0])/(after[1]-before[1]),...(i?{}:{hw,init_s,preload})}));
  messages.push({role:'assistant',content:text});
 }
}finally{srv.close();assert.equal(await w.close(),0)}
