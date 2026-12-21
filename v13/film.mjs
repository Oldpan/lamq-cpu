// Real token-event replay. Three independent timelines aligned by stage.
// Dependencies for this optional export only: @napi-rs/canvas, FFmpeg and CJK fonts.
import fs from 'node:fs';
import {createRequire} from 'node:module';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {raster} from './vision.mjs';
const {createCanvas,loadImage,GlobalFonts}=createRequire(import.meta.url)('@napi-rs/canvas');
const out=process.argv[2]||'results', root=out+'/',W=1920,H=1080;
for(const weight of ['Regular','Bold']){
 const f='/usr/share/fonts/opentype/noto/NotoSansCJK-'+weight+'.ttc';
 if(fs.existsSync(f))GlobalFonts.registerFromPath(f,'Noto Sans CJK SC');
}
const json=path=>JSON.parse(fs.readFileSync(path,'utf8'));
const read=path=>fs.readFileSync(path,'utf8');
const canvas=createCanvas(W,H),c=canvas.getContext('2d');
const paper='#f4f4fb',ink='#1e2037',muted='#61677e',violet='#5941cb',white='#ffffff',line='#dfe0ed';
const font='"Noto Sans CJK SC","DejaVu Sans",sans-serif';
const fmt=n=>Number(n).toLocaleString('en-US'),clock=s=>Math.floor(s/60)+' 分 '+String(Math.floor(s%60)).padStart(2,'0')+' 秒';
function rect(x,y,w,h,fill,r=0){
 c.beginPath();c.roundRect(x,y,w,h,r);c.fillStyle=fill;c.fill();
}
function text(s,x,y,size=25,color=ink,bold=false,align='left',maxw=Infinity){
 c.font=(bold?'700 ':'400 ')+size+'px '+font;c.textBaseline='middle';c.fillStyle=color;c.textAlign=align;
 if(maxw<Infinity)c.fillText(s,x,y,maxw);else c.fillText(s,x,y);
}
function fit(src,x,y,w,h){
 const scale=Math.min(w/src.width,h/src.height);
 const a=src.width*scale,b=src.height*scale;c.save();c.beginPath();c.roundRect(x,y,w,h,13);c.clip();
 rect(x,y,w,h,'#f6f7fa');c.drawImage(src,x+(w-a)/2,y+(h-b)/2,a,b);c.restore();
}
const data=json(root+'summary.json');
for(const [i,r] of data.entries()){
 const d=root+r.mode+'/'; r.col=['#118371','#6440da','#cd5418'][i];r.dir=d;
 r.img=await Promise.all(['draft','final'].map(n=>loadImage(fs.readFileSync(d+n+'.png'))));
 r.draft=json(d+'draft.json');r.review=json(d+'review.json');
 r.events=read(d+'draft.events').trim().split('\n').map(JSON.parse);
 r.edits=read(d+'edit-'+(r.review.attempts.length-1)+'.events').trim().split('\n').map(JSON.parse);
 r.svg=read(d+'draft.svg');r.partial=new Map();
}
function head(title,subtitle,side){
 rect(0,0,W,H,paper);rect(51,36,52,45,violet,10);text('π',77,55,31,white,true,'center');
 text('PI HARNESS    /    QWEN4-35B-A3B    +    LAMQ VISION',119,58,21,violet,true);
 text(side,1864,60,23,muted,false,'right');text(title,51,125,47,ink,true);text(subtitle,1863,126,25,muted,false,'right');
}
function base(r,i){
 const x=50+i*614;rect(x,182,592,813,white,24);rect(x+24,213,15,15,r.col,8);
 text(r.title,x+51,218,33,ink,true);return x;
}
function foot(s){text('AMD EPYC 9V74    /    9 vCPU    /    纯 CPU    /    2.5 bpw 视觉塔',54,1034,22,muted);text(s,1862,1034,22,muted,false,'right')}
function summary(){
 head('鹈鹕骑自行车 · 三档思考对照','上排为初稿，下排为看图修改后的终稿','LAMQ 3.5 GB Stock   /   v13');
 data.forEach((r,i)=>{
  const x=base(r,i);
  text(clock(r.total),x+568,220,25,muted,false,'right');
  fit(r.img[0],x+20,257,552,316);fit(r.img[1],x+20,588,552,316);
  text(r.tps.toFixed(2)+' tok/s',x+24,949,25,ink,true);
  text(fmt(r.output)+' token',x+568,949,24,muted,false,'right');
 });
 foot('总耗时含两轮推理及看图，速度为合并的 decode 吞吐');
}
summary();
fs.writeFileSync(root+'LAMQ-v13-Pelicans.png',canvas.toBuffer('image/png'));
if(process.argv.includes('--still'))process.exit(0);
function cutAt(events,t){
 let lo=0,hi=events.length;while(lo<hi){const m=(lo+hi)>>1;if(events[m][0]<=t)lo=m+1;else hi=m}return lo;
}
function closePartial(svg,limit){
 let s=svg.slice(0,limit);s=s.slice(0,s.lastIndexOf('>')+1);
 if(s.indexOf('<svg')<0)return null;
 if(s.lastIndexOf('<!--')>s.lastIndexOf('-->'))s=s.slice(0,s.lastIndexOf('<!--'));
 const stack=[];
 for(const [tag,slash,name] of s.matchAll(/<(\/?)([\w-]+)\b[^>]*>/g)){
  if(slash)stack.pop();else if(!tag.endsWith('/>'))stack.push(name);
 }
 return s+stack.reverse().map(n=>'</'+n+'>').join('');
}
async function stageImage(r,count){
 const content=r.events.slice(0,count).map(x=>x[2]).join(''),pos=content.indexOf('<svg');
 if(pos<0)return null;const limit=content.lastIndexOf('>')+1-pos;if(limit<=0)return null;
 if(limit>=r.svg.length)return r.img[0];if(r.lastLimit===limit)return r.last;
 r.lastLimit=limit;
 try{const partial=closePartial(r.svg,limit);if(partial)r.last=await loadImage(raster(partial,620))}catch{}
 return r.last;
}
const fps=20,secs=60,clamp=x=>Math.min(1,Math.max(0,x)),encoder=spawn('ffmpeg',['-hide_banner','-v','error','-y','-f','rawvideo','-pix_fmt','rgba','-s','1920x1080','-r',String(fps),'-i','-','-an','-vcodec','libx264','-threads','6','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',root+'LAMQ-v13-Pelicans.mp4'],{stdio:['pipe','inherit','inherit']});
const done=once(encoder,'exit');
for(let f=0;f<secs*fps;f++){
 const t=f/fps;
 if(t>=50)summary();
 else{
  const edit=t>=32,finished=t>=44,initial=t<4;
  const title=initial?'使用 svg 画一个鹈鹕骑自行车':finished?'第三步 · 渲染修改结果':edit?'第二步 · 看图并修改 SVG':'第一步 · 生成初稿';
  head(title,initial?'同一提示词，三档思考强度':finished?'保留模型实际提交的修改':edit?'Pi 将渲染图与源码交回模型':'根据真实输出逐步渲染','分阶段同步回放   /   非等速');
  for(const [i,r] of data.entries()){
   const x=base(r,i),events=edit?r.edits:r.events,meta=edit?r.review.attempts.at(-1):r.draft;
   const p=clamp(edit?(t-32)/12:(t-4)/26),start=events[0][0],end=events.at(-1)[0],ms=start+p*(end-start);
   const count=initial?0:cutAt(events,ms),event=events[Math.max(0,count-1)],n=p>=1?meta.output:count?event[1]:0;
   const stage=initial?'准备开始':finished?'终稿':edit?'视觉回看':p===1?'初稿完成':'正在绘制';
   text(stage,x+568,220,24,r.col,true,'right');
   const img=finished?r.img[1]:edit||p>=1?r.img[0]:initial?null:await stageImage(r,count);
   if(img)fit(img,x+20,260,552,418);else{
    rect(x+20,260,552,418,'#f5f5fb',16);text('〈svg〉',x+296,438,49,r.col,true,'center');
    text(meta.thought?fmt(meta.thought)+' 个思考 token':'直接开始绘制',x+296,520,24,muted,false,'center');
   }
   rect(x+24,705,544,7,line,4);if(p>0)rect(x+24,705,Math.max(7,p*544),7,r.col,4);
   const dur=initial?0:p===1?meta.wall:ms/1000;
   const speed=n>1&&dur>meta.ttft?(n-1)/(dur-meta.ttft):0;
   text('本轮生成',x+25,758,22,muted);text(fmt(n)+' token',x+566,758,26,ink,true,'right');
   text('平均生成速度',x+25,816,22,muted);text(speed>0?speed.toFixed(2)+' tok/s':'—',x+566,816,26,ink,true,'right');
   text('本轮引擎耗时',x+25,874,22,muted);text(clock(dur),x+566,874,26,ink,true,'right');
   rect(x+22,913,548,57,'#f5f5fb',13);
   const label=finished?'改动 '+r.lines.length+' 行  ·  查看终稿':edit?r.vision.tokens+' 视觉 token  ·  编码 '+r.vision.seconds.toFixed(2)+' 秒':initial?'贪心解码  ·  MTP 深度 2':'开始可见输出前用时 '+(start/1000).toFixed(1)+' 秒';
   text(label,x+296,940,21,r.col,true,'center',514);
  }
  foot(edit?'修改指令执行完成后更新图像':'思考阶段已快进，计数包含思考 token');
 }
 if(!encoder.stdin.write(canvas.data()))await once(encoder.stdin,'drain');
}
encoder.stdin.end();const [exit]=await done;if(exit)throw Error('ffmpeg exit '+exit);
