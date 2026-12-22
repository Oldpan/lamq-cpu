#pragma once
// Each proposal still needs exact acceptance by the target. Hysteresis
// avoids chasing individual rejections. Reset the controller per request.
struct ProposalDepth {
 int fixed=0,depth=2,accepted=0,offered=0;
 int rounds[4]{};
#ifdef LAMQ_V16
 int streak=0;
 bool adaptive=env("V16_POLICY","recent")=="recent";
#endif
 explicit ProposalDepth(const string& mode){
  if(mode!="auto"){
   check(mode=="1"||mode=="2"||mode=="3","V14_DEPTH must be auto, 1, 2 or 3");
   fixed=depth=mode[0]-'0';
  }
 }
 int budget(int remaining)const{return min(depth,remaining-1);}
 void observe(int hits,int n){
  if(!n)return;
  ++rounds[n];
  if(fixed)return;
#ifdef LAMQ_V16
  // Two successful one-step proposals enable the second position.
  // Only pay for a third position after three full pairs in a row.
  // Rejecting the first token twice demotes immediately. Keep the
  // three-position path only while the last position pays its cost.
  if(adaptive){
   if(hits==n)streak=max(0,streak)+1;
   else if(hits==0||depth==3)streak=min(0,streak)-1;
   else streak=0;
   if((depth==1&&streak>=2)||(depth==2&&streak>=3)){++depth;streak=0;}
   else if(depth>1&&streak<=-2){--depth;streak=0;}
   return;
  }
#endif
  offered+=n;accepted+=hits;
  if(offered<8)return;
  if(accepted*8>=offered*7)depth=min(3,depth+1);
  else if(accepted*8<offered*(depth==3?6:4))depth=max(1,depth-1);
  else if(depth==1&&accepted*8>=offered*5)depth=2;
  offered=accepted=0;
 }
};
inline int threads_from(const char* key,int initial){
 int n=stoi(env(key,to_string(initial)));
 check(n>0&&n<=256,string(key)+" outside 1..256");
 return n;
}
