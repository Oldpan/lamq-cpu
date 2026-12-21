import {render,worker} from './engine.mjs';
import assert from 'node:assert/strict';
const w=worker();
try {
 const messages=[{role:'user',content:'Return just the number 82.'}];
 const prefix=render(messages);
 const follow=render([...messages,{role:'assistant',content:'82'},{role:'user',content:'Now just 15.'}]);
 const a=await w.run({raw:follow,limit:10,prefix,cache:1});
 const b=await w.run({raw:prefix,limit:10,cache:2});
 const c=await w.run({raw:prefix,limit:10,cache:2});
 assert.equal(a.pinned,b.input);assert.equal(c.cached,b.input);assert.deepEqual(c.ids,b.ids);
 assert.equal(b.text.trim(),'82');assert.equal(a.text.trim(),'15');
 console.log('PASS nonterminal prefix reused as a new standalone prompt and replayed',a.pinned,b.cached,c.cached);
}finally{w.close()}
