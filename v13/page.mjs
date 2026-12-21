import fs from 'node:fs';
import {PNG} from 'pngjs';
const modes=['off','high','xhigh'],results=process.argv[2]||'results';
const load=f=>JSON.parse(fs.readFileSync(f,'utf8'));
const dur=t=>Math.floor(t/60)+' 分 '+String(Math.floor(t%60)).padStart(2,'0')+' 秒';
const entries=modes.map((mode,index)=>{
 const dir=results+'/'+mode+'/';
 const draft=load(dir+'draft.json'),review=load(dir+'review.json');
 const a=PNG.sync.read(fs.readFileSync(dir+'draft.png')),b=PNG.sync.read(fs.readFileSync(dir+'final.png'));
 if(a.width!==b.width||a.height!==b.height)throw Error('canvas size changed');
 const image=new PNG({width:a.width,height:a.height});let changed=0;
 for(let i=0;i<a.data.length;i+=4){
  const d=Math.max(...[0,1,2].map(j=>Math.abs(a.data[i+j]-b.data[i+j])));
  if(d>8){changed++;image.data.set([246,30,92,255],i)}
  else{const v=Math.round(199+.20*(.299*a.data[i]+.587*a.data[i+1]+.114*a.data[i+2]));image.data.set([v,v+1,Math.min(255,v+4),255],i)}
 }
 const all=[draft,...review.attempts],sum=k=>all.reduce((a,b)=>a+b[k],0);
 const tps=(sum('output')-all.length)/(sum('wall')-sum('ttft'));
 const total=draft.elapsed+review.elapsed,vision=review.vision;
 const data={mode,title:['Off','High','xHigh'][index],draftS:draft.elapsed,reviewS:review.elapsed,total,totalLabel:dur(total),tps:+tps.toFixed(2),output:sum('output'),thought:sum('thought'),changed:100*changed/(a.width*a.height),peak:Math.max(...all.map(a=>a.rssGiB)),observation:review.patch.observation,lines:review.patch.lines,vision,attempts:review.attempts.length};
 return {...data,png:['draft','final'].map(name=>fs.readFileSync(dir+name+'.png','base64')).concat(PNG.sync.write(image).toString('base64')),svg:['draft','final'].map(name=>fs.readFileSync(dir+name+'.svg','base64')),patch:review.patch.changes};
});
const info=entries.map(({png,svg,patch,...rest})=>rest);
fs.writeFileSync(results+'/summary.json',JSON.stringify(info,null,2));
const html=fs.readFileSync('gallery.html','utf8').replace('/*PAYLOAD*/[]',()=>JSON.stringify(entries).replaceAll('<','\\u003c'));
fs.writeFileSync(results+'/LAMQ-v13-Pelicans.html',html);
console.log(info.map(x=>[x.title,x.tps,x.output,x.totalLabel,x.changed.toFixed(2)]));
