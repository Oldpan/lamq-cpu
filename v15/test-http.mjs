import assert from 'node:assert/strict';
import {listen} from '../v13/adapter.mjs';

// Explicit barrier: if the adapter buffers the whole reply the first
// body read times out. This test never reports simulated model timings.
const messages=[{role:'user',content:'你好'}];
let release;
const gate=new Promise(r=>release=r);
let calls=0;
const mock={v15:true,async run(req){
 const base={input:30,output:5,cached:20,thought:0,ended:1,ids:[]};
 switch(++calls){
  case 1:
   assert(req.chat&&!req.thinking&&req.cache===2&&req.session==='travel');
   req.onText('');req.onText('你');
   await gate;req.onText('好');
   return {...base,text:'你好'};
  case 2:
   assert(!req.onText&&!req.chat);return {...base,text:'not json'};
  case 3:
   assert(!req.onText&&!req.chat);return {...base,text:'{"n":5}'};
  case 4:
   assert(!req.onText&&!req.chat);
   return {...base,text:'<tool_call><function=f></function></tool_call>'};
  case 5:
   assert(!req.onText&&req.thinking&&!req.chat);return {...base,text:'done'};
  case 6:
   req.onText('首');throw Error('inference aborted');
  case 7:
   assert(!req.onText&&req.chat&&req.cache===0);
   return {...base,text:'plain'};
  default: throw Error('unexpected retry');
 }
}};
const srv=await listen(mock);
function request(extra){
 return fetch(srv.baseUrl+'/chat/completions',{method:'POST',signal:AbortSignal.timeout(5000),
  body:JSON.stringify({messages,stream:true,...extra})});
}
function events(s){
 assert(s.endsWith('data: [DONE]\n\n'));
 return s.trim().split('\n\n').slice(0,-1).map(line=>JSON.parse(line.slice(6)));
}
try{
 const res=await request({cache_session:'travel'}),reader=res.body.getReader();
 assert.equal(res.status,200);
 let s='';
 while(!s.includes('\n\n'))s+=Buffer.from((await reader.read()).value).toString();
 assert(s.includes('你'));release();
 for(;;){const r=await reader.read();if(r.done)break;s+=Buffer.from(r.value).toString()}
 const a=events(s);
 assert.equal(new Set(a.map(x=>x.id)).size,1);
 assert.equal(a[0].choices[0].delta.role,'assistant');
 assert.equal(a.map(x=>x.choices[0]?.delta.content).join(''),'你好');
 assert.equal(a.at(-2).choices[0].finish_reason,'stop');
 assert.equal(a.at(-1).usage.prompt_tokens_details.cached_tokens,20);
 const j=events(await (await request({response_format:{type:'json_object'}})).text());
 assert.equal(j[0].choices[0].delta.content,'{"n":5}');
 const t=events(await (await request({tools:[{type:'function',function:{name:'f'}}]})).text());
 assert.equal(t[0].choices[0].delta.tool_calls[0].function.name,'f');
 const h=events(await (await request({reasoning_effort:'high'})).text());
 assert.equal(h[0].choices[0].delta.content,'done');
 const e=events(await (await request({})).text());
 assert.equal(e.at(-1).error.message,'inference aborted');
 const n=await (await request({stream:false,cache:false})).json();
 assert.equal(n.choices[0].message.content,'plain');
 assert.equal((await request({messages:[]})).status,400);
 assert.equal(calls,7);
 console.log('PASS live delivery, usage, JSON retries, tools, thinking, error framing and opt-out');
}finally{release();srv.close()}
