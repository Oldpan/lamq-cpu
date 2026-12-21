import Ajv from 'ajv';
import {randomUUID} from 'node:crypto';
export function validator(schema){
 if (!schema||typeof schema!=='object'||Array.isArray(schema)) throw Error('Expected a JSON Schema object');
 const check=new Ajv({strictSchema:true,strictTypes:false,strictTuples:false,strictRequired:false,ownProperties:true,allErrors:false,coerceTypes:false,addUsedSchema:false}).compile(schema);
 if (check.$async) throw Error('Async schemas are not supported');
 return obj=>{if(!check(obj)) throw Error('Schema validation failed: '+JSON.stringify(check.errors[0]));return obj};
}
const namePattern=/^[a-zA-Z0-9_-]{1,64}$/;
export function buildTools(tools){
 if(!Array.isArray(tools))throw Error('Expected tools array');
 const map=new Map();
 for(const t of tools){
  const f=t?.function;
  if(t.type!=='function'||typeof f?.name!=='string'||!namePattern.test(f.name)||map.has(f.name))throw Error('Invalid or duplicate function');
  const schema=f.parameters??{type:'object',additionalProperties:false};
  map.set(f.name,{schema,check:validator(schema)});
 }
 return map;
}
function parseValue(s,schema){
 if(schema?.type==='string')return s;
 if(schema?.type&&schema.type!=='string'&&!Array.isArray(schema.type))return JSON.parse(s);
 try{return JSON.parse(s)}catch{return s}
}
export function parseCalls(text,registry,verify=true){
 const calls=[];let content='',last=0;
 for(const match of text.matchAll(/<tool_call>\s*<function=([\w-]+)>([\s\S]*?)<\/function>\s*<\/tool_call>/g)){
  const [whole,name,args]=match,entry=registry.get(name);
  if(!entry)throw Error('Unexpected tool '+name);
  const obj=Object.create(null);
  let i=0;
  for(const p of args.matchAll(/<parameter=([^<>\s]+)>([\s\S]*?)<\/parameter>/g)){
   if(args.slice(i,p.index).trim()||Object.hasOwn(obj,p[1])||['__proto__','constructor','prototype'].includes(p[1]))throw Error('Malformed parameter');
   const key=p[1];
   obj[key]=parseValue(p[2].replace(/^\r?\n|\r?\n$/g,''),entry.schema.properties?.[key]);
   i=p.index+p[0].length;
  }
  if(args.slice(i).trim())throw Error('Malformed function arguments');
  if(verify)entry.check(obj);
  calls.push({id:'call_'+randomUUID().replaceAll('-','').slice(0,20),type:'function',function:{name,arguments:JSON.stringify(obj)}});
  content+=text.slice(last,match.index);last=match.index+whole.length;
 }
 content+=text.slice(last);
 if(/<\/?tool_call\b|<\/?function[=>]|<\/?parameter[=>]/.test(content))throw Error('Incomplete tool call');
 return calls.length?{role:'assistant',content:content.trim()||null,tool_calls:calls}:{role:'assistant',content};
}
export function jsonFormat(format){
 if(!format||format.type==='text')return null;
 const schema=format.type==='json_object'?{type:'object'}:format.type==='json_schema'?format.json_schema?.schema:null;
 if(!schema)throw Error('Invalid response_format');
 const check=validator(schema);
 return {schema,parse(text){return check(JSON.parse(text))}};
}
