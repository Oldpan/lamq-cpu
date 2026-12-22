// Compare every emitted target row (248,320 FP32 scores per token).
// One process per variant, separate greedy inputs. Only hashes leave the test.
import {spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import {createInterface} from 'node:readline';
import {fileURLToPath} from 'node:url';
import assert from 'node:assert/strict';
import {render,cpuDefaults} from '../v13/engine.mjs';
import {prompts} from './prompts.mjs';
const root=fileURLToPath(new URL('../',import.meta.url));
const limit=Number(process.env.LIMIT||17);
const cases=(process.env.CASES||'code,zh,svg,table').split(',');
const variants=(process.env.VARIANTS||'v15,3,4,6').split(',');
assert(variants[0]==='v15'&&Number.isInteger(limit)&&limit>0&&limit<=256);
let reference=[];
for(const variant of variants){
 const old=variant==='v15';
 const env={...cpuDefaults,...process.env,V16_TIER:old?'3':variant};
 const child=spawn('v16/local/'+(old?'base-trace':'trace'),[],{cwd:root,env,stdio:['pipe','pipe','inherit','pipe']});
 const finished=new Promise((resolve,reject)=>{child.once('close',resolve);child.once('error',reject)});
 const rows=[],bytes=248320*4;
 let partial=Buffer.alloc(0);
 child.stdio[3].on('data',buf=>{
  let chunk=Buffer.concat([partial,buf]);
  while(chunk.length>=bytes){
   rows.push(createHash('sha256').update(chunk.subarray(0,bytes)).digest('hex'));
   chunk=chunk.subarray(bytes);
  }
  partial=chunk;
 });
 const ids=[],counts=[];
 const lines=createInterface({input:child.stdout});
 child.stdin.end(cases.map(task=>{
  const raw=render([{role:'user',content:prompts[task]}]);
  return limit+' -1 0 0 0 '+Buffer.from(raw).toString('hex')+' 0 0\n';
 }).join(''));
 for await(const line of lines){
  const [type,...a]=line.split(' ');
  if(type==='T')ids.push(Number(a[1]));
  if(type==='D')counts.push(Number(a[2]));
  if(type==='E')throw Error(line);
 }
 assert.equal(await finished,0);assert.equal(partial.length,0);
 assert.equal(counts.length,cases.length);assert.equal(rows.length,counts.reduce((a,b)=>a+b));
 if(old)reference={rows,ids,counts};
 const digest=x=>createHash('sha256').update(JSON.stringify(x)).digest('hex');
 const unequal=rows.map((x,i)=>x===reference.rows[i]?null:i).filter(x=>x!=null);
 console.log(JSON.stringify({variant,cases,counts,limit,rows:rows.length,logits:rows.length*248320,
  rows_hash:digest(rows),ids_hash:digest(ids),unequal}));
 if(digest(reference)!==digest({rows,ids,counts}))process.exitCode=1;
}
