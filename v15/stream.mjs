import {randomUUID} from 'node:crypto';

// Lazily open the HTTP response so validation errors keep their status code.
// The caller only enables live writes for text without tools or constraints.
export function liveSSE(res){
 const meta={id:'chatcmpl-'+randomUUID(),created:Math.floor(Date.now()/1000),
             object:'chat.completion.chunk',model:'lamq-stock'};
 function emit(choices,extra={}){
  res.write('data: '+JSON.stringify({...meta,choices,...extra})+'\n\n');
 }
 return {
  write(content){
   if(!content||res.destroyed||res.writableEnded)return;
   const first=!res.headersSent;
   if(first){
    res.writeHead(200,{'Content-Type':'text/event-stream; charset=utf-8',
     'Cache-Control':'no-cache, no-transform','X-Accel-Buffering':'no'});
   }
   const delta=first?{role:'assistant',content}:{content};
   emit([{index:0,delta,finish_reason:null}]);
  },
  end({choices,usage}){
   emit([{index:0,delta:{},finish_reason:choices[0].finish_reason}]);
   emit([],{usage});
   res.end('data: [DONE]\n\n');
  }
 };
}
