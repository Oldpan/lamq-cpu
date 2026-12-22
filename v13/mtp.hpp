#pragma once
#include "model.hpp"
constexpr int VOC=248320;
int max_id(const Vec&v,int r=0){
 const float*a=v.data()+r*VOC;
 // Reduce in blocks, then choose the earliest matching lane. No reordering
 // of equal maxima across tokens. Model outputs are finite.
 __m512 m=_mm512_loadu_ps(a);
 for(int i=16;i<VOC;i+=16)m=_mm512_max_ps(m,_mm512_loadu_ps(a+i));
 float hi=_mm512_reduce_max_ps(m);
 const float* z=a+VOC;
 for(int i=0;i<VOC;i+=16){
  unsigned bits=_mm512_cmp_ps_mask(_mm512_loadu_ps(a+i),_mm512_set1_ps(hi),_CMP_EQ_OQ);
  if(bits){z=a+i+__builtin_ctz(bits);break;}
 }
 check(z!=a+VOC,"missing maximum");
 if(!isfinite(*z))throw runtime_error("nonfinite score");
 return int(z-a);
}
bool is_end(int id){return id==248044||id==248046;}
#ifdef LAMQ_V16
#include "../v16/propose.hpp"
#endif
struct Draft {
 Model& target;
#ifdef LAMQ_V16
 ProposalRows proposals{target};
#endif
 Store steer,luts;
 Layer l;
 Linear fe,fh,down,up;
 Vec ne,nh,norm;
 int pos=0;
 Draft(Model&m):target(m){
  string home=env("MTP","/tmp/lamq-mtp")+"/";
  Object info(home+"manifest.json"),meta(home+"layer_00_meta.json");
  check(info["format"].str()=="qwen4-mtp-1","MTP bundle format");
  luts.read(home+"luts.safetensors");steer.read(home+"steering.safetensors");
  for(string name:{"rtr3","lm8"}){
   auto &t=luts[name],&r=m.lut[name];
   check(t.bytes==r.bytes&&memcmp(t.p,r.p,t.bytes)==0,"MTP and target lookup tables differ");
  }
  l.pack.read(home+"layer_00_packed.safetensors",false);
  // Slot 3 selects the full-attention path, without PLE or a target layer index.
  l.index=3;string p="mtp.layers.0.";
  meta["linears"].each([&](string k,J v){l.linears[k].load(l.pack,"lin."+k+".",v["fmt"].str(),luts);});
  for(string name:{"self_attn.k_proj","self_attn.v_proj"})l.linears[name].dense(steer[p+name+".weight"]);
  l.kv.open(context_cap);
  if(context_cap>BUDGET)l.qsa.load(steer,p+"self_attn.indexer.",context_cap);
  l.router.dense(steer[p+"mlp.gate.weight"]);
  for(auto& [key,v]:steer.table)if(key.rfind(p,0)==0 && v.bytes<400000)l.w[key.substr(p.size())]=values(v);
  l.register_experts(meta["experts"],luts);
  for(auto&e:l.experts)check(e.length==0&&e.g==3&&e.d==3,"bad MTP expert");
  fe.dense(steer["mtp.fc_embedding.weight"]);fh.dense(steer["mtp.fc_hidden.weight"]);
  ne=values(steer["mtp.pre_fc_norm_embedding.weight"]);nh=values(steer["mtp.pre_fc_norm_hidden.weight"]);
  p="mtp.hyper_connection_mixer.";norm=values(steer[p+"hc_norm.weight"]);
  down.dense(steer[p+"input_mix_weight_down.weight"]);up.dense(steer[p+"input_mix_weight_up.weight"]);
 }
 Vec input(const IDs& ids,const float*prev){
  Vec e=target.embeddings(ids,pos+1),h(prev,prev+8192*ids.size());
  normalize(e,ne.data(),2048);normalize(h,nh.data(),8192);
  auto b=fe(e),x=fh(h);
  for(size_t j=0;j<ids.size()*4;j++)for(int i=0;i<2048;i++)x[j*2048+i]+=b[(j/4)*2048+i];
  return x;
 }
 Vec angles(int n){
  Vec rot(n*64);
  for(int i=0;i<n;i++)for(int j=0;j<32;j++){
   float phase=float(target.frame.rope(pos+1+i,j))*(1.f/powf(10000000.f,j/32.f));
   rot[i*64+j]=cosf(phase);rot[i*64+32+j]=sinf(phase);
  }
  return rot;
 }
 void truncate(int n){
  check(n>=0&&n<=pos,"invalid draft cache length");
  l.kv.rewind(n);pos=n;
 }
 // Materialize only K and V for teacher-forced history. No later computation
 // in the one-layer drafter updates its KV state.
 void sync(const IDs& ids,const float*prev){
  if(ids.empty())return;
  int t=ids.size();Vec wide=input(ids,prev),gate;
  auto z=l.hc(wide,"attn",gate);
  auto k=l.linear("self_attn.k_proj",z),v=l.linear("self_attn.v_proj",z);
  normalize(k,l.weight("self_attn.k_norm.weight"),256);auto rot=angles(t);
  for(int i=0;i<t*2;i++){
   float*a=k.data()+i*256;auto c=rot.data()+i/2*64;
   for(int j=0;j<32;j++){
    float u=a[j],w=a[j+32];a[j]=u*c[j]-w*c[j+32];a[j+32]=u*c[j+32]+w*c[j];
   }
  }
  if(context_cap>BUDGET){
   auto ik=l.qsa.index(z);l.qsa.ingest(pos,ik,rot);
  }
  l.kv.append(pos,k,v);l.kv.release();pos+=t;
 }
 int predict(int id,Vec& h){
  auto x=input({id},h.data());auto rot=angles(1);Mapping* scratch=nullptr;
  l.forward(x,{},pos,rot,scratch);++pos;h=move(x);
  Vec z=h;normalize(z,norm.data(),8192);auto a=down(z);activate(a,true,.25f);
  auto b=up(a);activate(b,false);
#ifdef LAMQ_V16
#ifdef LAMQ_PROFILE
  double start=now();
#endif
  int best=proposals.best(target,blend(z,b));
#ifdef LAMQ_PROFILE
  met.head+=now()-start;
#endif
  return best;
#else
#ifdef LAMQ_PROFILE
  double start=now();auto logits=target.project(blend(z,b));met.head+=now()-start;
  return max_id(logits);
#else
  return max_id(target.project(blend(z,b)));
#endif
#endif
 }
};
