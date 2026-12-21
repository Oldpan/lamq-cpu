import {raster,hash} from './vision.mjs';
import {Type} from '@mariozechner/pi-ai';
export function sourcePrompt(svg,prompt){
 const lines=svg.split('\n');
 return '\n原任务：'+prompt+'。图片是你刚画好的初稿渲染图，下方是对应 SVG 源码。\n请看实际画面，找出最影响「鹈鹕正在骑车」观感的一处具体问题，结合源码直接修好它。优先主体轮廓、身体比例、骑车姿势与接触关系。保留原画风与画布。只调用一次 edit_svg 完成修改。\n每处替换写成一整行：原行号|新的完整 SVG 元素。可在一行写多个元素。最多改 8 行，行号不可重复。保留未修改的行。不要写 Markdown。\n'+lines.map((x,i)=>(i+1)+'|'+x).join('\n');
}
export function apply(svg,changes){
 const lines=svg.split('\n'),touched=new Set();
 for(const entry of changes.trim().split(/\r?\n/)){
  if(!entry.trim())continue;
  const hit=entry.match(/^\s*(\d+)\s*\|\s*(.*)$/);
  if(!hit)throw Error('Use one source line number and | per complete replacement');
  const n=Number(hit[1]),xml=hit[2].trim();
  if(touched.has(n)||n<=1||n>=lines.length||touched.size>=8)throw Error('Bad line number or too many replacements: '+n);
  if(xml&&!xml.startsWith('<'))throw Error('Expected SVG markup at '+n);
  if(/<\/?svg\b/i.test(xml))throw Error('Cannot replace the canvas');
  touched.add(n);lines[n-1]=xml;
 }
 const after=lines.join('\n');
 if(!touched.size||after.replace(/\s/g,'')===svg.replace(/\s/g,''))throw Error('No edits');
 const png=raster(after,1200);
 if(hash(png)===hash(raster(svg,1200)))throw Error('Rendered pixels unchanged');
 return {after,png,lines:[...touched]};
}
export function editor(svg,save){
 return {name:'edit_svg',label:'Edit generated SVG',description:'修改当前 SVG 中的原始行并渲染。changes 是多行字符串，每行格式为 行号|完整替换内容。可用空内容删除该行。',
  parameters:Type.Object({observation:Type.String({description:'一句中文描述画面中实际看到的问题'}),changes:Type.String({description:'1 到 8 个行号与替换值，用换行分隔，不要 JSON 转义 XML 引号。'})},{additionalProperties:false}),
  async execute(id,args){
   const patch=apply(svg,args.changes);save(patch,{...args,lines:patch.lines,tool:'edit_svg'});
   return {content:[{type:'text',text:'Saved.'}],details:{lines:patch.lines},terminate:true};
  }};
}
