// Node is the driver only. Run a fresh worker per case. Each request uses the
// Stock text template (Off), greedy sampling, FP32 KV and no prefix cache.
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import assert from 'node:assert/strict';
import fs from 'node:fs';
const root=fileURLToPath(new URL('../',import.meta.url));
const sum=x=>createHash('sha256').update(x).digest('hex');
const prompts={
  code:'Write a short Python function that counts the unique characters in a string. Include tests.',
  svg:'使用 svg 画一个鹈鹕骑自行车',
  zh:'请用通俗中文向一位刚入门的工程师解释 MoE 模型。请用三个具体例子分别说明路由器、共享专家、冷专家的作用，并给出两个可能影响推理速度的因素。每个例子请写一段完整的解释。',
  table:'Analyze these observations and write a paragraph explaining trends and outliers. Include each row ID and the exact numeric values in your explanation.\n'+Array.from({length:16},(_,i)=>'R'+(100+i)+' | latency_ms = '+(30+i*47%169)).join('\n')
};
const cases=(process.env.CASES||'code,zh,svg,table').split(',');
const names=(process.env.VARIANTS||'v13,v14').split(',');
const limit=+(process.env.LIMIT||65), rounds=+(process.env.ROUNDS||3);
const warm=+(process.env.WARM||0);
const base={OMP_NUM_THREADS:'9',DECODE_THREADS:'8',OMP_WAIT_POLICY:'PASSIVE',GOMP_SPINCOUNT:'200000',MALLOC_ARENA_MAX:'2',MALLOC_MMAP_THRESHOLD_:'16777216',PIN:'1',RESERVE:'1',STAGE:'1',READERS:'2',ASYNC_HINTS:'0',EARLY_DROP:'1',HYBRID:'1',FLEX:'1'};
const variants={v13:{},v14:{},direct34:{V14_DIRECT:'34'},direct3:{V14_DIRECT:'3'},early:{V14_DIRECT:'0'},d1:{V14_DEPTH:'1'},d2:{V14_DEPTH:'2'},six:{DECODE_THREADS:'6'},four:{DECODE_THREADS:'4'},base14:{V14_DIRECT:'0',V14_PAIRS:'0',V14_DEPTH:'2',V14_OVERLAP:'0'},
  pairs:{V14_DIRECT:'0',V14_DEPTH:'2',V14_OVERLAP:'0'},overlap:{V14_DIRECT:'0',V14_DEPTH:'2'},d3:{V14_DEPTH:'3'},
  split:{V14_READER_CPUS:'2',DECODE_THREADS:'7'},free:{V14_READER_CPUS:'0'},
  solo:{READERS:'1'},async:{ASYNC_HINTS:'1'},gather:{HYBRID:'0'},
  full:{DECODE_THREADS:'9',V14_READER_CPUS:'0'}};
assert(Number.isInteger(limit)&&limit>=2&&limit<=65536&&Number.isInteger(rounds)&&rounds>0);
// Linux reports hypervisor steal in the eighth CPU counter. It is a VM-wide
// scheduling diagnostic. Never scale or discard a throughput sample with it.
function cpuTime(){
 try {
  const v=fs.readFileSync('/proc/stat','utf8').split('\n')[0].trim().split(/\s+/).slice(1,9).map(Number);
  if(v.length===8)return [v[7],v.reduce((a,b)=>a+b,0)];
 } catch {}
 return null;
}
const seen=new Map();
async function run(name,task,round){
 assert(Object.hasOwn(variants,name)&&Object.hasOwn(prompts,task));
 const raw='<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n'+prompts[task]+'<|im_end|>\n<|im_start|>assistant\n<think></think>';
 const opts={...base,...variants[name]};
 const binary=name==='v13'?(process.env.V13_BIN||'v13/worker'):(process.env.V14_BIN||'v14/worker');
 const env={...process.env,...opts};
 // Do not silently inherit tuning overrides from a prior experiment.
 for(const key of ['V14_DIRECT','V14_DEPTH','V14_OVERLAP','V14_PAIRS','V14_READER_CPUS'])
  if(!Object.hasOwn(opts,key))delete env[key];
 const started=performance.now(),cpuStart=cpuTime();
 const trace=process.env.TRACE_TARGET==='1';
 const child=spawn(binary,[],{cwd:root,env,stdio:trace?['pipe','pipe','pipe','pipe']:['pipe','pipe','pipe']});
 const hash=createHash('sha256');let bytes=0;
 if(trace)child.stdio[3].on('data',s=>{hash.update(s);bytes+=s.length});
 let err='',text=[],ids=[],stats;
 const done=new Promise((resolve,reject)=>{child.once('error',reject);child.once('close',resolve)});
 child.stderr.on('data',s=>err+=s);
 const input=createInterface({input:child.stdout});
 child.stdin.on('error',e=>{err+=String(e)});
 child.stdin.end(limit+' -1 0 0 0 '+Buffer.from(raw).toString('hex')+' 0 0\n');
 for await(const line of input){
  let [k,...a]=line.split(' ');
  if(k==='T'){ids.push(+a[1]);text.push(Buffer.from(a[2],'hex'))}
  if(k==='D')stats=a.map(Number);
  if(k==='E')err+=line;
 }
 const rc=await done,cpuEnd=cpuTime();
 if(rc!==0||!stats)throw Error(binary+' rc='+rc+' '+err);
 const [n,cached,out,thought,ttft,wall,kib,ok,total,ended]=stats;
 assert(cached===0&&thought===0&&ids.length===out-ended&&out<=limit&&(!ended?out===limit:true));
 const signature=sum(JSON.stringify({ids,ended}));
 const key=task;
 const logits=trace?hash.digest('hex'):'';
 if(trace)assert.equal(bytes,out*248320*4);
 const match=!seen.has(key)||seen.get(key)===n+signature+logits;
 seen.set(key,seen.get(key)||n+signature+logits);
 const row={name,task,round,limit,n,out,ended,ttft,pp:n/ttft,decode_s:wall-ttft,tg:(out-1)/(wall-ttft),wall,process_s:(performance.now()-started)/1000,peak_GiB:kib/1048576,accepted:ok,offered:total,match,signature,text_sha256:sum(Buffer.concat(text)),prompt_sha256:sum(raw)};
 if(cpuStart&&cpuEnd&&cpuEnd[1]>cpuStart[1])
  row.vm_steal_pct=100*(cpuEnd[0]-cpuStart[0])/(cpuEnd[1]-cpuStart[1]);
 if(trace)row.logits_sha256=logits;
 if(err.trim())row.profile=err.trim();
 if(process.env.SHOW==='1')console.error(Buffer.concat(text).toString());
 console.log(JSON.stringify(row));
 if(!match)throw Error('Output changed: '+name+' '+task);
}
for(let r=1-warm;r<=rounds;r++){
 for(const [i,task] of cases.entries()){
  let order=names.slice();
  if((r-1+i)%2)order.reverse();
  for(const name of order)await run(name,task,r);
 }
}
