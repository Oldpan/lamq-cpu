import fs from 'node:fs';
import assert from 'node:assert/strict';
import {worker,render} from './engine.mjs';
const w=worker(),log=process.argv[2]||'results/cache.jsonl';
const rows=Array.from({length:40},(_,i)=>'R'+(100+i)+' | latency_ms = '+(30+(i*47)%169)+'\n').join('');
const base='Lookup table. Return just the requested integer.\n'+rows;
const A='Latency of R139? Only the number.',B='Latency of R100? Only the number.';
async function test(tag,q,cache,source=base,cut=true){
 const raw=render([{role:'user',content:source+q}]),prefix=cut?raw.slice(0,raw.indexOf(q)):'';
 const r=await w.run({raw,limit:20,cache,prefix});
 fs.appendFileSync(log,JSON.stringify({tag,...r})+'\n');
 console.log(tag,r.input,r.cached,r.output,r.ttft,r.wall,r.rssGiB,r.text.trim());return r;
}
try{
 fs.writeFileSync(log,'');
 const a=await test('build-A',A,1);
 const b=await test('hit-B',B,1);
 const again=await test('hit-A',A,1);
 const other=base.replace('R100 | latency_ms = 30','R100 | latency_ms = 87');
 const c=await test('mutated-C',B,2,other,false);
 const full=await test('full-hit-C',B,2,other,false);
 const ref=await test('no-cache-B',B,0,base,false);
 const refCut=await test('matched-cut-B',B,0);
 assert.ok(a.pinned>=2&&a.pinned===b.cached&&a.pinned===again.cached);
 assert.ok(!c.cached&&full.cached===c.input);
 for(const [x,y] of [[a,again],[b,ref],[b,refCut],[c,full]])assert.deepEqual(x.ids,y.ids);
 assert.equal(b.text.trim(),'30');assert.equal(c.text.trim(),'87');
 assert.equal(a.text.trim(),String(30+(39*47)%169));
 console.log('PASS');
}finally{w.close()}
