import {Agent} from '@mariozechner/pi-agent-core';
import {Type} from '@mariozechner/pi-ai';
import {worker} from './engine.mjs';
import {listen} from './adapter.mjs';
import assert from 'node:assert/strict';
import fs from 'node:fs';
const dry=process.argv.includes('--mock');
const w=dry?{i:0,async run(){return {text:this.i++===0?'<tool_call>\n<function=lookup_stock>\n<parameter=sku>\nGX-42\n</parameter>\n</function>\n</tool_call>':'{"sku":"GX-42","bin":"C17","available":23}',ended:true,input:123,cached:this.i>1?123:0,output:17,thought:0}},close(){}}:worker();
const start=performance.now();
const stats=[],calls=[],srv=await listen(w,0,m=>{stats.push(m);console.log('turn',stats.length,m.input,m.cached,m.output,m.wall)});
const model={id:'lamq-stock',name:'LAMQ Stock',baseUrl:srv.baseUrl,provider:'lamq',api:'openai-completions',reasoning:false,input:['text'],contextWindow:65536,maxTokens:256,cost:{input:0,output:0,cacheRead:0,cacheWrite:0},compat:{supportsDeveloperRole:false,supportsUsageInStreaming:true,supportsReasoningEffort:false,maxTokensField:'max_tokens',supportsStore:false}};
const record={sku:'GX-42',bin:'C17',available:23};
const tool={name:'lookup_stock',label:'Inventory',description:'Return the storage bin and available unit count for an exact product SKU.',parameters:Type.Object({sku:Type.String()},{additionalProperties:false}),execute:async(id,args)=>{
 calls.push({name:'lookup_stock',args});console.log('execute',args);
 if(args.sku!==record.sku||calls.length>1)throw Error('No matching inventory entry or duplicate call');
 return {content:[{type:'text',text:JSON.stringify(record)}],details:{source:'test-inventory'}};
}};
const response_format={type:'json_schema',json_schema:{name:'stock',strict:true,schema:{type:'object',properties:{sku:{type:'string'},bin:{type:'string'},available:{type:'integer'}},required:['sku','bin','available'],additionalProperties:false}}};
const agent=new Agent({initialState:{model,systemPrompt:'Use the inventory tool exactly once before answering. Return the actual inventory record.',tools:[tool]},getApiKey:()=> 'local',
 onPayload(p){if(stats.length>=4)throw Error('Turn budget exhausted');return {...p,temperature:0,max_tokens:144,response_format}}});
try{
 await agent.prompt('Check stock for SKU GX-42 using lookup_stock. Return sku, bin, and available as JSON.');
 const last=agent.state.messages.at(-1);if(last.errorMessage)throw Error(last.errorMessage);
 const final=JSON.parse(last.content.filter(t=>t.type==='text').map(t=>t.text).join(''));
 const result={calls,final,stats,total:(performance.now()-start)/1000};
 console.log('response',final);
 assert.equal(calls.length,1);assert.deepEqual(calls[0].args,{sku:'GX-42'});assert.deepEqual(final,record);assert.ok(stats.at(-1).cached>0);
 if(!dry)fs.writeFileSync('results/pi.json',JSON.stringify(result,null,2));
}finally{srv.close();w.close()}
