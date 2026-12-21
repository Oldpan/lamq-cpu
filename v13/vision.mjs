import {Resvg} from '@resvg/resvg-js';
import {PNG} from 'pngjs';
import jpeg from 'jpeg-js';
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {render} from './engine.mjs';
export const hash=x=>createHash('sha256').update(x).digest('hex');
export function raster(svg,width=1200){
 if(typeof svg!=='string'||svg.length>512000||!/^<svg\b/i.test(svg.trim())||
    /<!DOCTYPE|<!ENTITY|<\s*(?:script|foreignObject|image|iframe|object|embed|animate\w*|set|a|style[^>]*href)\b|\son[a-z]+\s*=|(?:href|src)\s*=\s*["'](?!#)|url\s*\(\s*["']?(?!#|["']#)[^#\s]|@import/i.test(svg))throw Error('Only self-contained static SVG is allowed');
 const resvg=new Resvg(svg,{fitTo:{mode:'width',value:width},background:'#ffffff',font:{loadSystemFonts:true,defaultFontFamily:'DejaVu Sans'}});
 if(resvg.width<=0||resvg.height<=0||resvg.height/resvg.width>4||resvg.width/resvg.height>4)throw Error('Invalid SVG aspect ratio');
 const img=resvg.render();return img.asPng();
}
function decode(src){
 if(!Buffer.isBuffer(src)||src.length<24||src.length>12*1024*1024)throw Error('Expected PNG or JPEG under 12 MiB');
 if(src[0]===137&&src.subarray(1,4).toString()==='PNG'){
  const w=src.readUInt32BE(16),h=src.readUInt32BE(20);
  if(w*h>12582912||!w||!h)throw Error('PNG dimensions');
  return PNG.sync.read(src);
 }
 if(src[0]===255&&src[1]===216)return jpeg.decode(src,{useTArray:true,maxResolutionInMP:12,maxMemoryUsageInMB:180});
 throw Error('Unsupported image format');
}
function resizePlan(n,m){
 const ratio=n/m,r=Math.max(1,ratio);
 return Array.from({length:m},(_,j)=>{
  let u=(j+.5)*ratio-.5,s=0,z=[];
  for(let i=Math.max(0,Math.ceil(u-2*r));i<=Math.min(n-1,Math.floor(u+2*r));i++){
   const x=Math.abs((i-u)/r),a=x<1?(1.5*x-2.5)*x*x+1:((-.5*x+2.5)*x-4)*x+2;
   z.push([i,a]);s+=a;
  }
  return z.map(([i,a])=>[i,a/s]);
 });
}
export function prepare(bytes,budget=262144){
 const {width:w,height:h,data}=decode(bytes);
 if(Math.max(h/w,w/h)>16||!(budget>=65536&&budget<=1048576))throw Error('Visual size or budget');
 let H=Math.round(h/32)*32,W=Math.round(w/32)*32;
 if(H*W>budget||H*W<65536||!H||!W){
  const big=H*W>budget,scale=Math.sqrt((big?budget:65536)/(w*h)),round=big?Math.floor:Math.ceil;
  H=Math.max(32,round(h*scale/32)*32);W=Math.max(32,round(w*scale/32)*32);
 }
 if(W>2048||H>2048||W*H>1048576)throw Error('Visual grid too large');
 const xs=resizePlan(w,W),ys=resizePlan(h,H),mid=new Float32Array(h*W*3),rgb=Buffer.alloc(W*H*3);
 for(let y=0;y<h;y++)for(let x=0;x<W;x++)for(const [i,a] of xs[x]){
  const p=(y*w+i)*4,q=(y*W+x)*3,t=data[p+3]/255;
  for(let k=0;k<3;k++)mid[q+k]+=a*(data[p+k]*t+255*(1-t));
 }
 for(let y=0;y<H;y++)for(let x=0;x<W*3;x++){
  let f=0;for(const [i,a] of ys[y])f+=mid[i*W*3+x]*a;
  rgb[y*W*3+x]=Math.min(255,Math.max(0,Math.round(f)));
 }
 return {W,H,rgb};
}
export function encode(src,budget){
 const t=performance.now();
 const {W,H,rgb}=prepare(src,budget);
 const binary=fileURLToPath(new URL('./vit',import.meta.url));
 const r=spawnSync(binary,[String(W),String(H)],{input:rgb,maxBuffer:12<<20,env:{...process.env,OMP_NUM_THREADS:process.env.VISION_THREADS||'8',OMP_WAIT_POLICY:'PASSIVE'}});
 if(r.error||r.status||r.stdout.length!==W*H*8)throw r.error||Error('ViT error: '+r.stderr);
 const stats={...JSON.parse(r.stderr),W,H,png_sha256:hash(src),rgb_sha256:hash(rgb),embedding_sha256:hash(r.stdout),full_s:(performance.now()-t)/1000};
 return {h:H/32,w:W/32,bytes:r.stdout,stats};
}
export function expand(raw,image){
 const p='<|image_pad|>';
 if(raw.split(p).length!==(image?2:1))throw Error('Image count mismatch');
 return image?raw.replace(p,p.repeat(image.w*image.h)):raw;
}
// Pi's image blocks use inline base64. There is no filesystem or URL loader.
export function promptOf(messages,effort,tools=[],budget){
 let data=null;
 const msgs=messages.map(m=>{
  if(!Array.isArray(m.content))return m;
  return {...m,content:m.content.map(part=>{
   if(part.type==='text')return part;
   if(data)throw Error('One image per context');
   if(part.type==='image'&&typeof part.data==='string')data=Buffer.from(part.data,'base64');
   else if(part.type==='image_url'){
    const url=part.image_url?.url??part.image_url;
    if(typeof url!=='string'||!/^data:image\/(png|jpeg);base64,/.test(url))throw Error('Use inline PNG or JPEG data');
    data=Buffer.from(url.slice(url.indexOf(',')+1),'base64');
   }else throw Error('Unsupported block type');
   return {type:'image'};
  })};
 });
 const image=data?encode(data,budget):null;
 const raw=expand(render(msgs,tools,effort),image);return {image,raw};
}
