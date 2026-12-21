import {worker,render} from './engine.mjs';
import {pi,prompt} from './pi-bridge.mjs';
import fs from 'node:fs';
const modes=process.argv.length>2?process.argv.slice(2):['off','high','xhigh'];
for(const mode of modes){
 const dir='results/'+mode;fs.mkdirSync(dir,{recursive:true});
 if(fs.existsSync(dir+'/draft.json'))continue;
 const w=worker();let stats;
 const started=performance.now();console.log('start',mode,new Date().toISOString());
 try{
 const agent=pi(mode,async(ctx,delta,effort)=>{
  const user=ctx.messages.at(-1), content=typeof user.content==='string'?user.content:user.content[0].text;
  if(content!==prompt||ctx.messages.length!==1)throw Error('unexpected prompt');
  const raw=render([{role:'user',content}],[],effort);
  console.log('mode',effort,'input',await w.run({raw,limit:0}));
  const fd=fs.openSync(dir+'/draft.events','w');
  const r=await w.run({raw,thinking:effort!=='off',seed:-1,limit:32768,onProgress:(i,t)=>{if(i===1||i%512===0)console.log('progress',mode,i,Math.round(t))},onText:(s,i,t)=>{delta(s);fs.writeSync(fd,JSON.stringify([Math.round(t*1000),i,s])+'\n')}});
  fs.closeSync(fd);const {ids,text,...meta}=r;stats=meta;return r;
 });
 await agent.prompt(prompt);
 const msg=agent.state.messages.at(-1);if(msg.errorMessage)throw Error(msg.errorMessage);
 const svg=msg.content[0].text.match(/<svg\b[\s\S]*?<\/svg>/i)?.[0];
 if(!svg)throw Error('incomplete drawing');
 fs.writeFileSync(dir+'/draft.svg',svg);
 const report={mode,prompt,...stats,elapsed:(performance.now()-started)/1000};
 fs.writeFileSync(dir+'/draft.json',JSON.stringify(report,null,2));console.log(report);
 }finally{w.close()}
}
