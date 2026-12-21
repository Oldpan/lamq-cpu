import http from 'node:http';
import {randomUUID} from 'node:crypto';
import {pathToFileURL} from 'node:url';
import {worker,render} from './engine.mjs';
import {promptOf} from './vision.mjs';
import {buildTools,parseCalls,jsonFormat} from './format.mjs';
import {liveSSE} from '../v15/stream.mjs';
// A fixed system message can be processed before serving requests.
// No user content is evaluated here. The worker still checks token identity.
export async function preloadSystem(w,system,session=''){
 if(!w.v15||typeof system!=='string')throw Error('Preloading requires v15 and a system string');
 const start=performance.now(),marker=randomUUID();
 const history=system?[{role:'system',content:system}]:[];
 const raw=render([...history,{role:'user',content:marker}]);
 const pos=raw.indexOf(marker);
 if(pos<1)throw Error('Unexpected user message template');
 // Mode 2 snapshots before the first output. Discard that prediction.
 const r=await w.run({raw:raw.slice(0,pos),limit:1,seed:-1,cache:2,session});
 return {tokens:r.input,elapsed_s:(performance.now()-start)/1000};
}
function normalize(m){
 if(!['user','assistant','system','developer','tool'].includes(m.role))throw Error('Invalid role');
 let content=m.content??'';
 if(!Array.isArray(content)&&typeof content!=='string')throw Error('Invalid text or image');
 if(Array.isArray(content)&&content.some(x=>x.type!=='text')&&!['tool','user'].includes(m.role))throw Error('Images belong in tool results or user messages');
 const result={role:m.role,content};
 if(m.tool_call_id)result.tool_call_id=m.tool_call_id;
 if(m.tool_calls?.length){
  if(m.role!=='assistant')throw Error('Unexpected tool_calls field');
  result.tool_calls=m.tool_calls.map(c=>({...c,function:{name:c.function.name,arguments:typeof c.function.arguments==='string'?JSON.parse(c.function.arguments):c.function.arguments}}));
 }
 return result;
}
export async function complete(w,p,trace=()=>{},stream){
 if(!p.messages?.length)throw Error('Empty messages');
 const msgs=p.messages.map(normalize),effort=p.reasoning_effort??'off';
 const choice=p.tool_choice??'auto';
 if(!['none','auto','required'].includes(choice))throw Error('Only auto/none/required are supported');
 const tools=choice==='none'?[]:p.tools??[],registry=buildTools(tools),format=jsonFormat(p.response_format);
 if(choice==='required'&&!registry.size)throw Error('No tool provided');
 const limit=p.max_completion_tokens??p.max_tokens??512;
 if(!Number.isInteger(limit)||limit<=0||limit>=65536||p.n>1)throw Error('Invalid generation limit');
 if(p.temperature!=null&&![0,1].includes(p.temperature))throw Error('Supported temperatures: 0 (greedy), 1 (top-k 20, top-p .95)');
 const seed=p.temperature===1?(p.seed??42):-1;
 if(!Number.isInteger(seed)||seed>2147483647||seed< -1)throw Error('Invalid seed');
 const prefixText=p.cache_prefix??'';
 if(typeof prefixText!=='string')throw Error('cache_prefix must be a string');
 if(format)msgs.unshift({role:'system',content:'For your final answer return only a JSON value matching this JSON Schema, without Markdown or extra text. '+JSON.stringify(format.schema)});
 if(choice==='required')msgs.unshift({role:'system',content:'You must call an available function.'});
 const stats=[];
 for(let attempt=0;attempt<2;attempt++){
  const {raw,image}=promptOf(msgs,effort,tools);
  const at=prefixText?raw.indexOf(prefixText):-1;
  if(prefixText&&at===-1)throw Error('Prefix text missing from prompt');
  const prefix=prefixText?raw.slice(0,at+prefixText.length):'';
  const chat=!!w.v15&&!registry.size&&!format&&!image&&effort==='off';
  const {ids,text,...m}=await w.run({raw,image,limit,thinking:effort!=='off',seed,cache:p.cache===false?0:prefix?1:2,prefix,
   chat,session:p.cache_session,onText:chat?stream?.write:undefined});
  if(image)m.vision=image.stats;stats.push(m);trace(m);
  try{
   // With no tools registered, XML examples in plain chat are literal text.
   const msg=chat?{role:'assistant',content:text}:parseCalls(text,registry);
   if(msg.tool_calls&&!m.ended)throw Error('Incomplete tool response');
   if(choice==='required'&&!msg.tool_calls)throw Error('Missing function call');
   if(format&&!msg.tool_calls){
    if(!m.ended)throw Error('Truncated JSON');
    msg.content=JSON.stringify(format.parse(msg.content));
   }
   const usage={prompt_tokens:m.input,completion_tokens:m.output,total_tokens:m.input+m.output,prompt_tokens_details:{cached_tokens:m.cached},completion_tokens_details:{reasoning_tokens:m.thought}};
   return {id:'chatcmpl-'+randomUUID(),model:'lamq-stock',object:'chat.completion',created:Math.floor(Date.now()/1000),choices:[{index:0,message:msg,finish_reason:msg.tool_calls?'tool_calls':m.ended?'stop':'length'}],usage,attempts:stats};
  }catch(e){
   if(attempt||!m.ended)throw Object.assign(Error(e.message),{status:422,attempts:stats});
   msgs.push({role:'user',content:'Try the request again. Correct the output format. '+e.message.slice(0,240)});
  }
 }
}
function send(res,status,obj){res.writeHead(status,{'Content-Type':'application/json'});res.end(JSON.stringify(obj))}
function bufferedSSE(res,r){
 const {id,created,model,usage}=r, {message,finish_reason}=r.choices[0];
 res.writeHead(200,{'Content-Type':'text/event-stream','Cache-Control':'no-cache'});
 const emit=(choices,extra={})=>res.write('data: '+JSON.stringify({id,created,model,object:'chat.completion.chunk',choices,...extra})+'\n\n');
 const delta={...message};
 if(delta.tool_calls)delta.tool_calls=delta.tool_calls.map((t,index)=>({index,...t}));
 emit([{index:0,delta,finish_reason:null}]);emit([{index:0,delta:{},finish_reason}]);emit([],{usage});
 res.end('data: [DONE]\n\n');
}
export async function listen(w,port=0,trace){
 const srv=http.createServer(async(req,res)=>{
  try{
   if(req.headers.origin)return send(res,403,{error:{message:'Local clients only'}});
   if(req.url==='/v1/models'&&req.method==='GET')return send(res,200,{object:'list',data:[{id:'lamq-stock',object:'model',owned_by:'local'}]});
   if(req.url!=='/v1/chat/completions'||req.method!=='POST')return send(res,404,{error:{message:'Endpoint not found'}});
   const chunks=[];let len=0;
   for await(const c of req){if((len+=c.length)>18000000)throw Error('Request too large');chunks.push(c)}
   const body=JSON.parse(Buffer.concat(chunks));
   const stream=body.stream&&w.v15?liveSSE(res):null;
   const r=await complete(w,body,trace,stream);
   if(res.destroyed)return;
   if(res.headersSent)stream.end(r);
   else if(body.stream)bufferedSSE(res,r);else send(res,200,r);
  }catch(e){
   if(res.destroyed)return;
   const err={error:{message:e.message},attempts:e.attempts};
   if(res.headersSent)res.end('data: '+JSON.stringify(err)+'\n\ndata: [DONE]\n\n');
   else send(res,e.status??400,err);
  }
 });
 await new Promise((resolve,reject)=>srv.on('error',reject).listen(port,'127.0.0.1',resolve));
 return {baseUrl:'http://127.0.0.1:'+srv.address().port+'/v1',close(){srv.close();srv.closeAllConnections()}};
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href){
 const w=worker();
 if(process.env.V15_PRELOAD_SYSTEM!==undefined){
  await w.ready;
  console.error('System prefix',await preloadSystem(w,process.env.V15_PRELOAD_SYSTEM,process.env.V15_PRELOAD_SESSION));
 }
 const srv=await listen(w,Number(process.env.PORT??8088));
 console.log(srv.baseUrl);
 process.once('SIGINT',()=>{srv.close();w.close()});
}
