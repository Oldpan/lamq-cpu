import {Agent} from '@mariozechner/pi-agent-core';
import {createAssistantMessageEventStream} from '@mariozechner/pi-ai';
export const prompt='使用 svg 画一个鹈鹕骑自行车';
export function pi(effort,invoke,tools=[],systemPrompt=''){
 const model={id:'qwen4-lamq-stock',name:'Qwen4 Stock',api:'lamq-cpu',provider:'local-cpu',reasoning:true,input:['text','image'],baseUrl:'local',contextWindow:65536,maxTokens:32768,cost:{input:0,output:0,cacheRead:0,cacheWrite:0}};
 const streamFn=(model,ctx)=>{
  const s=createAssistantMessageEventStream();
  const part={type:'text',text:''};
  const msg={role:'assistant',api:model.api,provider:model.provider,model:model.id,content:[part],timestamp:Date.now(),stopReason:'stop',usage:{input:0,output:0,cacheRead:0,cacheWrite:0,totalTokens:0,cost:{...model.cost,total:0}}};
  queueMicrotask(async()=>{
   try{
    s.push({type:'start',partial:msg});
    s.push({type:'text_start',contentIndex:0,partial:msg});
    const r=await invoke(ctx,(str)=>{part.text+=str;s.push({type:'text_delta',contentIndex:0,delta:str,partial:msg})},effort);
    part.text=r.text;
    s.push({type:'text_end',contentIndex:0,content:part.text,partial:msg});
    if(r.calls?.length){
     for(const c of r.calls)msg.content.push({type:'toolCall',id:c.id,name:c.function.name,arguments:JSON.parse(c.function.arguments)});
     msg.stopReason='toolUse';
    }else if(!r.ended)msg.stopReason='length';
    Object.assign(msg.usage,{input:r.input-r.cached,cacheRead:r.cached,output:r.output,totalTokens:r.input+r.output});
    s.push({type:'done',reason:msg.stopReason,message:msg});s.end();
   }catch(e){msg.stopReason='error';msg.errorMessage=String(e.stack||e);s.push({type:'error',reason:'error',error:msg});s.end()}
  });
  return s;
 };
 return new Agent({initialState:{model,systemPrompt,tools,thinkingLevel:effort},streamFn,getApiKey:()=> 'local'});
}
