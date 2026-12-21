import fs from 'node:fs';
import assert from 'node:assert/strict';
import {apply} from './edit.mjs';
import {hash,raster} from './vision.mjs';
import {prompt} from './pi-bridge.mjs';
const root=process.argv[2]||'results';
const load=name=>JSON.parse(fs.readFileSync(root+'/'+name,'utf8'));
const data=load('summary.json');
const probes=load('probes.json');
assert.match(probes[0].text,/red circle/i);
assert.match(probes[1].text,/blue square/i);
assert.equal(probes[1].cached,0);assert.equal(probes[2].cached,probes[2].input);
assert.equal(probes[1].vision.embedding_sha256,probes[2].vision.embedding_sha256);
assert.notEqual(probes[0].vision.embedding_sha256,probes[1].vision.embedding_sha256);
assert.match(load('api-check.json').choices[0].message.content,/blue square/i);
const rows=['档位,阶段,输入token,其中视觉token,生成token,其中思考token,视觉编码秒,模型首token秒,首token到可见输出秒,可见输出到结束秒,decode_tok_s,原生进程峰值GiB,阶段总秒'];
for(const r of data){
 const dir=r.mode+'/',d=load(dir+'draft.json'),v=load(dir+'review.json');
 assert.equal(prompt,d.prompt);assert.equal(prompt,v.prompt);
 assert.equal(d.mode,r.mode);assert.equal(v.mode,r.mode);
 const src=fs.readFileSync(root+'/'+dir+'draft.svg','utf8');
 const buf=file=>fs.readFileSync(root+'/'+dir+file);
 assert.equal(hash(src),v.draft_sha256);assert.equal(hash(buf('input.png')),v.vision.png_sha256);
 assert.equal(hash(raster(src,v.width)),v.vision.png_sha256);assert.equal(hash(raster(src,1200)),hash(buf('draft.png')));
 const p=apply(src,v.patch.changes);
 assert.deepEqual(p.lines,v.patch.lines);assert.equal(p.after,buf('final.svg').toString());assert.equal(hash(p.after),v.patch.svg_sha256);assert.equal(hash(p.png),v.patch.image_sha256);assert.equal(hash(buf('final.png')),hash(p.png));assert.ok(r.changed>0);
 const all=[d,...v.attempts];
 for(const [j,m] of all.entries()){
  const events=buf(j?'edit-'+(j-1)+'.events':'draft.events').toString().trim().split('\n').filter(Boolean).map(JSON.parse);
  if(j===0)assert.ok(events.map(x=>x[2]).join('').includes(src));
  if(j>0)assert.equal(events.map(x=>x[2]).join(''),buf('edit-'+(j-1)+'.txt').toString());
  for(let i=1;i<events.length;i++){assert.ok(events[i][0]>=events[i-1][0]);assert.equal(events[i][1],events[i-1][1]+1)}
  if(m.visible!==null)assert.ok(m.visible>=m.ttft-.03&&m.visible<=m.wall+.15);else assert.ok(j>0&&j<all.length-1);
  assert.ok(Math.abs(m.tps-(m.output-1)/(m.wall-m.ttft))<.001);
  if(j===0||j===all.length-1)assert.equal(m.ended,1);
  rows.push([r.title,j?'视觉回看'+j:'初稿',m.input,j?v.vision.tokens:0,m.output,m.thought,j===1?v.vision.seconds:0,m.ttft.toFixed(3),Math.max(0,(m.visible??m.wall)-m.ttft).toFixed(3),(m.visible===null?0:m.wall-m.visible).toFixed(3),m.tps.toFixed(3),m.rssGiB.toFixed(3),j===0?d.elapsed.toFixed(3):j===all.length-1?v.elapsed.toFixed(3):''].join(','));
 }
 console.log(r.mode,r.totalLabel,r.lines,r.changed.toFixed(3)+'%',v.attempts.length,'attempt(s), hashes and events OK');
}
fs.writeFileSync(root+'/timings.csv','\ufeff'+rows.join('\r\n')+'\r\n');
