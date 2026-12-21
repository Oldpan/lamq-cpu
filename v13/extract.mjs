import fs from 'node:fs';
import {worker} from './engine.mjs';
import {listen} from './adapter.mjs';
import assert from 'node:assert/strict';
const cases=[
 ['在 EPYC CPU 实测：prefill 25.3 tok/s，decode 7.4 tok/s。',{device:'CPU',prefill:25.3,decode:7.4,measured:true}],
 ['用 GPU 估计 decode 能有 83 tok/s，未跑测试，没提预填充。',{device:'GPU',prefill:null,decode:83,measured:false}],
 ['GPU 上实测解码 61.2 tok/s，预填充 1050 tok/s。',{device:'GPU',prefill:1050,decode:61.2,measured:true}],
];
const schema={type:'object',additionalProperties:false,properties:{device:{type:'string',enum:['CPU','GPU']},prefill:{type:['number','null']},decode:{type:['number','null']},measured:{type:'boolean'}},required:['device','prefill','decode','measured']};
const prefix='从下面一条记录提取设备类型、prefill 和 decode 的 tok/s 数值、是否实测。未给出的速度写 null。记录如下。\n';
const w=worker(),srv=await listen(w);
const rows=[];
try{
 for(const [query,expected] of cases){
  const body={model:'lamq-stock',messages:[{role:'user',content:prefix+query}],max_tokens:128,cache_prefix:prefix,temperature:0,response_format:{type:'json_schema',json_schema:{name:'metrics',strict:true,schema}}};
  const res=await fetch(srv.baseUrl+'/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const json=await res.json();const actual=res.ok?JSON.parse(json.choices[0].message.content):null;
  let exact=true;try{assert.deepEqual(actual,expected)}catch{exact=false}
  const row={query,expected,actual,exact,status:res.status,attempts:json.attempts,error:json.error};
  rows.push(row);console.log(row.status,row.exact,actual,json.attempts?.map(a=>[a.input,a.cached,a.wall]));
 }
 fs.writeFileSync('results/extract.json',JSON.stringify(rows,null,2));
}finally{srv.close();w.close()}
