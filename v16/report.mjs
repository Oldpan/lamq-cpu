// node v16/report.mjs v16/results/{profile15,speed,eval}.jsonl
import fs from 'node:fs';
const sum=(rows,fn)=>rows.reduce((s,x)=>s+fn(x),0);
const median=xs=>{xs.sort((a,b)=>a-b);return (xs[Math.floor((xs.length-1)/2)]+xs[Math.floor(xs.length/2)])/2};
const pct=(n,d)=>100*n/d;
const print=o=>console.log(JSON.stringify(o,(_,x)=>typeof x==='number'?+x.toFixed(4):x));
function wilson(k,n){
 const z=1.96,p=k/n,f=1+z*z/n,a=p+z*z/(2*n),b=z*Math.sqrt((p*(1-p)+z*z/(4*n))/n);
 return [(a-b)*100/f,(a+b)*100/f];
}
for(const file of process.argv.slice(2)){
 const rows=fs.readFileSync(file,'utf8').trim().split('\n').filter(Boolean).map(x=>JSON.parse(x));
 if(!rows.length)continue;
 console.log(file);
 if(rows[0].target){
  const companion=file.replace(/\.jsonl$/,'-speed.jsonl');
  if(companion!==file&&fs.existsSync(companion)){
   const meta=fs.readFileSync(companion,'utf8').trim().split('\n').map(x=>JSON.parse(x));
   if(meta.length!==rows.length)throw Error('profile and timing row counts differ');
   for(const [i,x] of rows.entries()){
    if(meta[i].input!==x.input||meta[i].out!==x.output)throw Error('mismatched profile order');
    x.variant=meta[i].variant;
   }
  }
  for(const [variant,group] of Object.entries(Object.groupBy(rows,x=>x.variant??'profile'))){
   console.log(variant);
   profile(group);
  }
 }else if(rows[0].suite){
  const groups=Object.groupBy(rows,x=>x.suite);
  for(const [suite,list] of Object.entries(groups)){
   const n=list.length,k=sum(list,x=>+x.correct);
   print({suite,k,n,pct:pct(k,n),wilson95:wilson(k,n),parsed:sum(list,x=>+x.parsed),
    limitHits:sum(list,x=>1-x.ended),seconds:sum(list,x=>x.wall),input:sum(list,x=>x.input),out:sum(list,x=>x.out),
    peak:Math.max(...list.map(x=>x.peak)),ttft:median(list.map(x=>x.ttft)),tg:sum(list,x=>x.out-1)/sum(list,x=>x.wall-x.ttft)});
  }
 }else{
  const groups=Object.groupBy(rows,x=>x.variant);
  const reference={};
  for(const x of rows)reference[x.task]??=x.hash;
  for (const [variant,list] of Object.entries(groups)){
   const pooled=a=>sum(a,x=>x.out-1)/sum(a,x=>x.wall-x.ttft);
   print({variant,n:list.length,matched:list.filter(x=>x.hash===reference[x.task]).length,
    pp:sum(list,x=>x.input)/sum(list,x=>x.ttft),tg:pooled(list),median:median(list.map(x=>x.tg)),
    min:Math.min(...list.map(x=>x.tg)),max:Math.max(...list.map(x=>x.tg)),ge8:list.filter(x=>x.tg>=8).length,
    peak:Math.max(...list.map(x=>x.peak)),accept:pct(sum(list,x=>x.accept),sum(list,x=>x.offers)),
    byTask:Object.fromEntries(Object.entries(Object.groupBy(list,x=>x.task)).map(([k,a])=>[k,pooled(a)]))});
  }
 }
}

function profile(rows){
  const tg=sum(rows,x=>x.wall-x.ttft),pp=sum(rows,x=>x.ttft);
  for(const [stage,seconds] of [['pp',pp],['target',tg],['draft',tg]]){
   const percent={};
   for(const key in rows[0][stage])percent[key]=pct(sum(rows,x=>x[stage][key]),seconds);
   print({stage,seconds,percent});
  }
  for(const [stage,seconds] of [['pp_os',pp],['tg_os',tg]]){
   const values={};
   for(const key in rows[0][stage])if(key!=='peakKiB')values[key]=sum(rows,x=>x[stage][key]);
   print({stage,...values,cores:(values.user+values.sys)/seconds});
  }
  for(const stage of ['pp_stage','tg_stage']){
   const v={};
   for(const key in rows[0][stage])v[key]=sum(rows,x=>x[stage][key]);
   print({stage,...v,retained_pct:pct(v.cold_groups-v.staged_groups,v.cold_groups)});
  }
  const decode={};
  for(const key of ['propose','verify','resync','producer_tail'])decode[key]=pct(sum(rows,x=>x[key]),tg);
  print({decode,pool_calls:sum(rows,x=>x.pool_calls),depth:[0,1,2,3].map(i=>{
   const col=j=>sum(rows,x=>x.depth[i][j]);
   return {d:i,rounds:col(0),ms:1000*col(1)/col(0),position_accept:pct(col(2),col(3))};
  })});
}
