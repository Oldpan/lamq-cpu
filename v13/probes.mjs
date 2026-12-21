import {raster,promptOf,encode} from './vision.mjs';
import {listen} from './adapter.mjs';
import {worker} from './engine.mjs';
import fs from 'node:fs';
import assert from 'node:assert/strict';
const make=s=>raster('<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">'+s+'</svg>',256);
const shapes=[make('<circle cx="128" cy="128" r="89" fill="#ed1320"/>'),make('<rect x="41" y="41" width="174" height="174" fill="#1145ed"/>')];
const question='What color and shape is centered on the white background? Answer in exactly two English words.';
const w=worker(),results=[];
try{
 for(const i of [0,1,1]){
  const {raw,image}=promptOf([{role:'user',content:[{type:'image',data:shapes[i].toString('base64'),mimeType:'image/png'},{type:'text',text:'\n'+question}]}],'off');
  console.log('image',i,image.stats.tokens,image.stats.seconds,raw.length);
  const {ids,...m}=await w.run({raw,image,limit:24,cache:2});
  console.log(i,m.input,m.cached,m.output,m.text);results.push({i,question,vision:image.stats,...m});
  fs.writeFileSync('results/probes.json',JSON.stringify(results,null,2));
 }
 assert.match(results[0].text,/red circle/i);assert.match(results[1].text,/blue square/i);assert.equal(results[1].cached,0);
 assert.equal(results[2].text,results[1].text);assert.equal(results[2].cached,results[2].input);
 const api=await listen(w);
 try{
  const body={model:'lamq-stock',messages:[{role:'user',content:[{type:'image_url',image_url:{url:'data:image/png;base64,'+shapes[1].toString('base64')}},{type:'text',text:'\n'+question}]}],max_tokens:24};
  const res=await fetch(api.baseUrl+'/chat/completions',{method:'POST',body:JSON.stringify(body)});
  const json=await res.json();
  fs.writeFileSync('results/api-check.json',JSON.stringify(json,null,2));
  assert.ok(res.ok,JSON.stringify(json.error));assert.equal(json.choices[0].message.content,results[2].text);
  console.log('HTTP',res.status,json.usage.prompt_tokens_details.cached_tokens,json.choices[0].message.content);
 }finally{api.close()}
 console.log('PASS');
}finally{w.close()}
