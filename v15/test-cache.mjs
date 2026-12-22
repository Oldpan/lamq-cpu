// Real model. Two slots total, one parked session. Never used as throughput data.
import assert from 'node:assert/strict';
import {worker,render} from '../v13/engine.mjs';
process.env.LAMQ_ENGINE=process.env.LAMQ_ENGINE==='v16'?'v16':'v15';
process.env.V15_SESSIONS='2';
process.env.V15_PARK_MIB='100';
const w=worker(),log=[];
const user=content=>({role:'user',content});
const a=[user('从一数到十，用中文逗号分隔。')];
async function turn(session,msgs,limit=6,extra={}){
 const x=await w.run({raw:render(msgs),limit,session,cache:2,chat:true,...extra});
 log.push({session,input:x.input,cached:x.cached,output:x.output,text:x.text,ended:x.ended,peak_GiB:x.rssGiB});
 return x;
}
function same(x,y){
 assert.deepEqual(x.ids,y.ids);assert.equal(x.text,y.text);
 assert.equal(x.ended,y.ended);assert.equal(x.output,y.output);
}
try{
 await w.ready;
 await assert.rejects(w.run({raw:'abc',session:'bad\nkey'}),/cache_session/);
 const first=await turn('A',a);
 assert.equal(first.cached,0);
 const next=[...a,{role:'assistant',content:first.text},user('继续。')];
 const other=await turn('B',a);
 assert.equal(other.cached,0);same(other,first);
 const restored=await turn('A',next);
 assert(restored.cached>first.input,'completion should survive eviction from active state');
 const c=await turn('C',[user('只答好。')],2);
 assert.equal(c.cached,0);
 const miss=await turn('B',next);
 assert.equal(miss.cached,0);same(restored,miss);
 const again=await turn('B',next);
 assert.equal(again.cached,again.input);same(again,miss);
 const edited=[...next,{role:'assistant',content:'七'},user('下一个？')];
 const changed=await turn('B',edited,2);
 assert.equal(changed.cached,miss.input,'edited assistant should roll back to prompt');
 const ref=await turn('B',edited,2,{cache:0});
 assert.equal(ref.cached,0);same(ref,changed);
 const mutated=await turn('B',[user('只回答城市名：中国首都是哪里？')],4);
 assert.equal(mutated.cached,0);
 const mutation=await turn('B',[user('只回答城市名：日本首都是哪里？')],4);
 assert.equal(mutation.cached,0);
 console.log(JSON.stringify(log,null,2));
}finally{assert.equal(await w.close(),0)}
