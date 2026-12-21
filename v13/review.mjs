import fs from 'node:fs';
import {pi,prompt} from './pi-bridge.mjs';
import {worker} from './engine.mjs';
import {raster,promptOf,hash} from './vision.mjs';
import {sourcePrompt,editor} from './edit.mjs';
import {parseCalls,buildTools} from './format.mjs';
const modes=process.argv.length>2?process.argv.slice(2):['off','high','xhigh'];
for(const mode of modes){
 const dir='results/'+mode;if(fs.existsSync(dir+'/review.json'))continue;
 const started=performance.now();
 console.log('review',mode,new Date().toISOString());
 const svg=fs.readFileSync(dir+'/draft.svg','utf8'),preview=raster(svg,512);
 fs.writeFileSync(dir+'/input.png',preview);
 fs.writeFileSync(dir+'/draft.png',raster(svg,1200));
 const w=worker(),attempts=[];let outcome=null,lastError='',attempt=0;
 const tool=editor(svg,(patch,details)=>{
  if(outcome)throw Error('Only one edit call permitted');
  outcome={...details,svg_sha256:hash(patch.after),image_sha256:hash(patch.png)};
  fs.writeFileSync(dir+'/final.svg',patch.after);fs.writeFileSync(dir+'/final.png',patch.png);
 });
 const tools=[{type:'function',function:{name:tool.name,description:tool.description,parameters:JSON.parse(JSON.stringify(tool.parameters))}}];
 const registry=buildTools(tools);
 const ask=sourcePrompt(svg,prompt);
 let original;
 try{
 while(!outcome&&attempt<2){
  const agent=pi(mode,async(ctx,delta,effort)=>{
   if(attempt>=2)throw Error('Retry budget used');
   if(!original){
    const user=ctx.messages.at(-1);
    original=promptOf([{role:'user',content:user.content}],effort,tools);
    console.log('ViT',original.image.stats);
   }
   const {image}=original;
   const raw=attempt===0?original.raw:original.raw.replace('<|im_end|>\n<|im_start|>assistant','\n上次的修改没有通过格式检查。请检查行号、竖线、元素闭合，重新调用 edit_svg。'+lastError.slice(0,180)+'<|im_end|>\n<|im_start|>assistant');
   const fd=fs.openSync(dir+'/edit-'+attempt+'.events','w');
   const seq=attempt++;
   const r=await w.run({raw,image,limit:32768,seed:-1,thinking:effort!=='off',cache:1,prefix:raw.slice(0,raw.lastIndexOf('</svg>')+6),
    onProgress:(i,t)=>{if(i===1||i%512===0)console.log('review progress',mode,i,Math.round(t))},
    onText:(s,i,t)=>{fs.writeSync(fd,JSON.stringify([Math.round(t*1000),i,s])+'\n')}
   }).finally(()=>fs.closeSync(fd));
   const {ids,text,...meta}=r;attempts.push(meta);
   fs.writeFileSync(dir+'/edit-'+seq+'.txt',text);
   if(!r.ended)throw Error('Review truncated');
   const parsed=parseCalls(text,registry);
   if(parsed.tool_calls?.length!==1)throw Error('Expected exactly one edit_svg call');
   delta(parsed.content||'');
   return {...r,text:parsed.content||'',calls:parsed.tool_calls};
  },[tool]);
  agent.subscribe(e=>{if(e.type==='tool_execution_end'&&e.isError){lastError=e.result.content[0].text;console.log('tool error',lastError.slice(0,160))}});
  const before=attempt;
  await agent.prompt({role:'user',content:[{type:'image',data:preview.toString('base64'),mimeType:'image/png'},{type:'text',text:ask}],timestamp:Date.now()});
  if(!outcome){
   lastError=agent.state.messages.at(-1)?.errorMessage||lastError||'Expected a valid edit_svg call';
   console.log('rejected',lastError.slice(0,240));if(attempt===before)throw Error(lastError);
  }
 }
 if(!outcome)throw Error('No valid patch: '+lastError);
 const result={mode,prompt,renderer:'resvg',width:512,draft_sha256:hash(svg),vision:original.image.stats,attempts,patch:outcome,elapsed:(performance.now()-started)/1000};
 fs.writeFileSync(dir+'/review.json',JSON.stringify(result,null,2));console.log('done',mode,result.elapsed,outcome.lines,outcome.observation);
 }finally{w.close()}
}
