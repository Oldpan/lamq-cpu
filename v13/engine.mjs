import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {fileURLToPath} from 'node:url';
import fs from 'node:fs';
import {Template} from '@huggingface/jinja';
const base=fileURLToPath(new URL('../',import.meta.url));
// Auditing and replaying a saved run must not require a model download.
let template;
export function render(messages,tools=[],effort='off'){
 template ??= new Template(fs.readFileSync((process.env.WEIGHTS||base+'weights')+'/chat_template.jinja','utf8').replace(/{%-?\s*(end)?generation\s*-?%}/g,''));
 return template.render({messages,tools,reasoning_effort:effort,add_generation_prompt:true});
}
export const cpuDefaults={OMP_NUM_THREADS:'9',DECODE_THREADS:'8',OMP_WAIT_POLICY:'PASSIVE',GOMP_SPINCOUNT:'200000',MALLOC_ARENA_MAX:'2',MALLOC_MMAP_THRESHOLD_:'16777216',PIN:'1',RESERVE:'1',STAGE:'1',READERS:'2',ASYNC_HINTS:'0',EARLY_DROP:'1',HYBRID:'1',FLEX:'1'};
export function worker(){
 const v16=process.env.LAMQ_ENGINE==='v16',v15=v16||process.env.LAMQ_ENGINE==='v15',v14=process.env.LAMQ_ENGINE==='v14';
 const defaults=cpuDefaults;
 const env={...process.env,...defaults};
 if(v14||v15){
  for(const k of Object.keys(defaults))if(process.env[k]!=null)env[k]=process.env[k];
 }
 const profile=process.env.LAMQ_PROFILE==='1'&&(v15||v16);
 const child=spawn(profile?(v16?'v16/local/profile':'v16/local/base-profile'):v16?'v16/worker':v15?'v15/worker':v14?'v14/worker':'v13/worker',[],{cwd:base,env,stdio:['pipe','pipe','inherit']});
 const exited=new Promise(resolve=>child.once('close',resolve));
 const lines=createInterface({input:child.stdout,crlfDelay:Infinity})[Symbol.asyncIterator]();
 async function read(){const r=await lines.next();if(r.done)throw Error("Engine closed "+child.exitCode);return r.value}
 let q=read().then(x=>{if(x!=='READY')throw Error(x)});
 function run({raw,limit=256,seed=-1,thinking=false,cache=0,prefix='',onText,onProgress,image,session='',chat=false}){
  const req=q.then(async()=>{
   if(prefix&&!raw.startsWith(prefix))throw Error('prefix mismatch');
   if(!raw||!Number.isSafeInteger(limit)||limit<0||limit>65536||!Number.isSafeInteger(seed)||seed< -1||seed>2147483647||![0,1,2,3].includes(cache))throw Error('Invalid request');
   const start=performance.now();
   if(image&&(!Number.isInteger(image.h)||!Number.isInteger(image.w)||image.h<1||image.w<1||image.h>64||image.w>64||image.h*image.w>1024||image.bytes.length!==image.h*image.w*8192))throw Error('Invalid image features');
   if(v15&&(typeof session!=='string'||!/^[a-zA-Z0-9._-]{0,64}$/.test(session)))throw Error('Invalid cache_session');
   const mode=v15&&chat&&cache===2&&!prefix&&!thinking&&!image?4:cache;
   const fields=[limit,seed,Number(thinking),mode,Buffer.byteLength(prefix),Buffer.from(raw).toString('hex'),image?.h??0,image?.w??0];
   if(v15&&session)fields.push(session);
   child.stdin.write(fields.join(' ')+'\n');
   if(image)child.stdin.write(image.bytes);
   const dec=new TextDecoder();let text='',visible=null;const ids=[];
   for(;;){
    const line=await read(),[type,...a]=line.split(' ');
    if(type==='P'){onProgress?.(+a[0],+a[1]);continue}
    if(type==='N')return +a[0];
    if(type==='E')throw Error(line);
    if(type==='T'){
     const str=dec.decode(Buffer.from(a[2],'hex'),{stream:true});
     ids.push(+a[1]);text+=str;
     if(str.trim()&&visible==null)visible=(performance.now()-start)/1000;
     if(onText)onText(str,+a[0],(performance.now()-start)/1000);
    }else if(type==='D'){
     const [input,cached,output,thought,ttft,wall,kib,ok,total,ended,pinned]=a.map(Number);
     const tail=dec.decode();
     if(tail&&onText)onText(tail,output,(performance.now()-start)/1000);
     return {text:text+tail,ids,input,cached,output,thought,ttft,visible,wall,rssGiB:kib/1048576,ok,total,ended,pinned,tps:output>1?(output-1)/(wall-ttft):null};
    }else throw Error('unexpected engine line');
   }
  });
  q=req.catch(()=>{});return req;
 }
 return {run,v15,ready:q,pid:child.pid,close(){child.stdin.end();return exited}};
}
