#pragma once
#include "qsa.hpp"
#include "cache.hpp"
#include "expand.hpp"
#include "stage.hpp"
#ifdef LAMQ_V16
#include "../v16/resident.hpp"
#endif
#ifdef LAMQ_PROFILE
struct StageCounts {
 long unique=0,miss=0,bytes=0;
 double barrier=0;
 void write(){
  cerr<<"{\"cold_groups\":"<<unique<<",\"staged_groups\":"<<miss
      <<",\"stagedMiB\":"<<bytes/1048576.<<",\"reader_fence\":"<<barrier<<"}";
  *this={};
 }
};
inline StageCounts io_counts;
#endif
inline const bool early_drop=env("EARLY_DROP","1")=="1";
struct ExpertBuffers {
 Vec a,b,c,sg;
 void ensure(size_t total){
  if(total*2048<=a.size())return;
  a.resize(total*2048);b.resize(total*1024);c.resize(total*512);sg.resize(total*512);
 }
};
struct Layer{
#ifdef LAMQ_V16
 Retained retained;
#endif
 int index;Store pack; Mapping cold;
 unordered_map<string,Vec> w;unordered_map<string,Linear> linears;Linear router;
 array<Expert,256> experts{};array<vector<int8_t>,256> hot_signs;
 Vec conv_hist,ple_hist,state;
 KV kv;QSA qsa;
 array<Vec,3> conv_after,ple_after,gdn_after;
 void rollback(int keep,int end){
  if(index%4==3){kv.rewind(end);}
  else{state.swap(gdn_after.at(keep-1));conv_hist.swap(conv_after.at(keep-1));}
  if(index==1)ple_hist.swap(ple_after.at(keep-1));
 }
 const float* weight(const string&k)const{return w.at(k).data();}
 Vec linear(const string&key,const Vec&x)const{return linears.at(key)(x);}
 void load(int number,Store& steering,Store&lut){
  index=number;string p=prefix(number);Object meta(root+p+"_meta.json");cold.openfile(root+p+"_cold.bin");pack.read(hot+p+"_packed.safetensors");
  meta["linears"].each([&](string k,J v){linears[k].load(pack,"lin."+k+".",v["fmt"].str(),lut);});
  string base="model.language_model.layers."+to_string(number)+".";
  for(auto &[name,t]:steering.table)if(name.rfind(base,0)==0&&name.substr(base.size())!="mlp.gate.weight"&&name.find("self_attn.indexer.")==string::npos&&t.dtype!="I64")w[name.substr(base.size())]=values(t);
  if(index%4==3){
   kv.open(context_cap);
   if(context_cap>BUDGET)qsa.load(steering,base+"self_attn.indexer.",context_cap);
  }
  router.dense(steering["split.routers.stock."+p]);
  auto ex=meta["experts"];
  ex["cold_index"].each([&](string id,J info){
   int g=info["gu_fmt"].str().back()-'0',d=info["dn_fmt"].str().back()-'0';
   i64 off=info["offset"].val(),len=info["nbytes"].val();
   check(off>=0&&!(off%4096)&&len==262144*g+131072*d+6208&&size_t(off+len)<=cold.size,"cold shape");
   auto a=cold.p+off,b=a+g*262144,c=b+2048,f=c+d*131072;
   experts.at(stoi(id))={a,(const Half*)b,lut["rtr"+to_string(g)].as<float>(),g,c,(const Half*)f,lut["rtr"+to_string(d)].as<float>(),d,f+4096,off,len};
  });
  register_experts(ex,lut);
 }
 void register_experts(J ex,Store& lut){
  for(string side:{"gu","dn"})ex[side+"_formats"].each([&](string fmt,J v){
   int k=fmt.back()-'0';string key="exp."+side+"."+fmt+".";
   auto& ids=pack[key+"eids"];auto& codes=pack[key+"codes"];auto& sc=pack[key+"scales"];
   auto table=lut[fmt].as<float>();
   for(int j=0;j<ids.dim();j++){
    int id=ids.as<int32_t>()[j];auto &e=experts.at(id);
    if(side=="gu"){e.gu=codes.p+j*k*262144;e.gs=sc.as<Half>()+j*1024;e.gl=table;e.g=k;}
    else{
     e.dn=codes.p+j*k*131072;e.ds=sc.as<Half>()+j*2048;e.dl=table;e.d=k;
     auto bits=pack[key+"s_in_bits"].p+j*64;auto& signs=hot_signs[id];signs.resize(512);
     for(int z=0;z<512;z++)signs[z]=((bits[z>>3]>>(z&7))&1)?1:-1;
     e.signs=(const Byte*)signs.data();
    }
   }
  });
  for(auto &e:experts)check(e.gu&&e.dn&&e.signs&&e.g>=2&&e.g<=4&&e.d>=2&&e.d<=4,"expert layout");
 }
 Vec hc(const Vec& x,const string& kind,Vec& gate){
  string p=kind+"_hyper_connection.";Vec z=x;
  normalize(z,weight(p+"hc_norm.weight"),8192);
  Vec d=linear(p+"input_mix_weight_down",z);activate(d,true,.25f);
  Vec a=linear(p+"input_mix_weight_up",d);activate(a,false);
  auto inj=weight(p+"block_inject_weight.weight");
  gate.resize(x.size()/2048);
  for(int i=0;i<int(gate.size());i++)gate[i]=dot(z.data()+8192*(i/4),inj+8192*(i%4),8192);
  activate(gate,false,.25f);for(auto&v:gate)v*=2;
  return blend(z,a);
 }
 void conv(Vec&x,Vec&hist,const string&p,int dilation){
  auto wt=weight(p+"conv1d.weight");if(hist.empty())hist.resize(8192*3*dilation);
  Vec tmp(x.size());
  for(size_t j=0;j<x.size();j+=8192){
   conv1(hist.data(),x.data()+j,wt,tmp.data()+j,8192,dilation);
   if(verifying&&j+8192<x.size())(dilation==1?conv_after:ple_after).at(j/8192)=hist;
  }
  x.swap(tmp);activate(x,true);
 }
 void apply_ple(Vec& x,const Vec&emb){
  Vec k=linear("ple.key_proj",emb),v=linear("ple.value_proj",emb),q=x;
  normalize(k,weight("ple.norm_key.weight"),8192);normalize(q,weight("ple.norm_query.weight"),8192);
  times(k,q);Vec gate(k.size()/2048);
  for(int i=0;i<int(gate.size());i++){
   float s=accumulate_row<false>(k.data()+2048*i,2048)/sqrtf(2048.f);
   gate[i]=s==0?0.f:copysignf(sqrtf(max(fabsf(s),1.e-6f)),s);
  }
  activate(gate,false);
  Vec y(x.size());mix(y,v,gate);Vec z=y;normalize(z,weight("ple.norm_conv.weight"),8192);conv(z,ple_hist,"ple.",3);add_vec(y,z);add_vec(x,y);
 }
 Vec recurrent(const Vec& x){
  string p="linear_attn.";int t=x.size()/2048;
  Vec h=linear(p+"in_proj_qkv",x);conv(h,conv_hist,p,1);
  Vec z=linear(p+"in_proj_z",x);activate(z,false);
  auto wa=weight(p+"in_proj_a.weight"),wb=weight(p+"in_proj_b.weight"),bias=weight(p+"dt_bias"),logs=weight(p+"A_log");
  Vec q(t*2048),k(q.size()),v(t*4096),beta(t*32),g(t*32);
  if(state.empty())state.resize(32*128*128);
  for(int r=0;r<t;r++){
   auto a=h.data()+8192*r;auto Q=q.data()+r*2048,K=k.data()+r*2048;copy_n(a,2048,Q);copy_n(a+2048,2048,K);copy_n(a+4096,4096,v.data()+r*4096);
   for(int i=0;i<16;i++){unit_inplace(Q+i*128,128,false);unit_inplace(K+i*128,128,false);}
   for(int i=0;i<2048;i++)Q[i]*=float(1/sqrt(128.0));
  }
  head_jobs(16,[&](int task){
   for(int j=task*2;j<task*2+2;j++)for(int r=0;r<t;r++){
    beta[r*32+j]=dot(x.data()+r*2048,wb+j*2048,2048);
    float a1=dot(x.data()+r*2048,wa+j*2048,2048)+bias[j];
    g[r*32+j]=-expf(logs[j])*(max(0.f,a1)+log1pf(expf(-fabsf(a1))));
   }
  });
  activate(beta,false);for(auto& a:g)a=expf(a);
  Vec y(v.size());
  double clock0=now();
  if(verifying){
   float* saved[3]{};
   for(int ix=0;ix<t-1;ix++){auto& slot=gdn_after.at(ix);slot.resize(state.size());saved[ix]=slot.data();}
   verify_gdn(state.data(),saved,q.data(),k.data(),v.data(),beta.data(),g.data(),y.data(),t);
  }else delta(state.data(),q.data(),k.data(),v.data(),beta.data(),g.data(),y.data(),t);
  met.recurrent+=now()-clock0;
  auto norm=weight(p+"norm.weight");for(int i=0;i<t*32;i++){
   float* a=y.data()+i*128;unit_inplace(a,128);
   for(int j=0;j<128;j++)a[j]*=norm[j];
  }
  times(y,z);return linear(p+"out_proj",y);
 }
 Vec attention(const Vec&x,int start,const Vec&rot){
  int t=x.size()/2048,end=start+t;
  string p="self_attn.";Vec raw=linear(p+"q_proj",x),k=linear(p+"k_proj",x),v=linear(p+"v_proj",x);
  Vec q(t*4096),gate(q.size());
  for(int i=0;i<t*16;i++){copy_n(raw.data()+512*i,256,q.data()+256*i);copy_n(raw.data()+512*i+256,256,gate.data()+256*i);}
  activate(gate,false);
  auto prepare=[&](Vec&z,int heads,const string&name){
   normalize(z,weight(p+name+"_norm.weight"),256);
   for(int i=0;i<t*heads;i++){
    auto a=z.data()+256*i;auto c=rot.data()+(i/heads)*64;
    for(int j=0;j<32;j++){
     float u=a[j],w=a[j+32];a[j]=u*c[j]-w*c[j+32];a[j+32]=u*c[j+32]+w*c[j];
    }
   }
  };
  prepare(q,16,"q");prepare(k,2,"k");
  kv.append(start,k,v);
  Vec y(q.size());
  double a=now();
  Vec iqk;
  if(context_cap>BUDGET){
   iqk=qsa.index(x);qsa.ingest(start,iqk,rot);
   sparse_queries+=max(0,end-max(start,BUDGET));
  }
  vector<Selection> picks(t);
  head_jobs(t,[&](int i){
   qsa.select(iqk.empty()?nullptr:iqk.data()+640*i,start+i+1,picks[i]);
  });
  qsa_time+=now()-a;a=now();
  if(t>=8){
   head_jobs(t*4,[&](int task){
    int i=task/4,head=(task%4)*4;
    attend_rows<4>(kv,q.data()+task*1024,y.data()+task*1024,head,picks[i]);
   });
  }else if(kv.quant){
   head_jobs(8,[&](int pair){
    for(int i=0;i<t;i++){
     int offset=4096*i+512*pair;
     attend_rows<2>(kv,q.data()+offset,y.data()+offset,pair*2,picks[i]);
    }
   });
  }else{
   head_jobs(16,[&](int h){
    for(int i=0;i<t;i++){
     auto offset=4096*i+256*h;
     attend_rows<1>(kv,q.data()+offset,y.data()+offset,h,picks[i]);
    }
   });
  }
  kv.release();attention_time+=now()-a;
  times(y,gate);return linear(p+"o_proj",y);
 }
 Vec shared(const Vec&x){
  string p="mlp.shared_expert.";Vec y=linear(p+"gate_proj",x);activate(y,true);
  times(y,linear(p+"up_proj",x));y=linear(p+"down_proj",y);
  Vec gate(x.size()/2048);auto w=weight("mlp.shared_expert_gate.weight");
  for(int i=0;i<int(gate.size());i++)gate[i]=dot(x.data()+2048*i,w,2048);
  activate(gate,false);
  for(int i=0;i<int(gate.size());i++)for(int j=0;j<2048;j++)y[i*2048+j]*=gate[i];
  return y;
 }
 static ExpertBuffers& scratch(){static thread_local ExpertBuffers large;return large;}
 Vec moe(const Vec&x,Mapping*&previous){
  int t=x.size()/2048,total=t*8;
  Vec scores=router(x),probs(total);vector<i64> ids(total);vector<int> order(total);
  for(int r=0;r<t;r++){
   auto row=scores.data()+256*r;int index[256];iota(index,index+256,0);
   partial_sort(index,index+8,index+256,[&](int l,int r){return row[l]>row[r]||(row[l]==row[r]&&l<r);});
   for(int j=0;j<8;j++){ids[r*8+j]=index[j];probs[r*8+j]=row[index[j]];}
   probabilities(probs.data()+8*r,8);
  }
  iota(order.begin(),order.end(),0);
  for(int e:ids)(t==1?met.tgf:met.ppf)[index*256+e]++;
  double at=now();
#ifdef LAMQ_V16
  int mask=t==1?cache.access(experts.data(),ids.data(),cold.fd,retained.slots.data()):0;
#else
  int mask=t==1?cache.access(experts.data(),ids.data(),cold.fd):0;
#endif
  array<uint8_t,256> misses{};
  bool prefill=!tiled&&t>1;
  bool stream=staged&&(verifying||prefill)&&t>1&&!cache.limit;
  array<int,256> slot{};IDs wanted;
  if(stream){
#ifdef LAMQ_V16
   for(int e:ids)if(experts[e].length&&!retained.slots[e]&&!slot[e]){
    wanted.push_back(e);slot[e]=int(wanted.size());
   }
   retained.assign(index,experts.data(),wanted,prefill);
#else
   for(int e:ids)if(experts[e].length&&!slot[e]){wanted.push_back(e);slot[e]=int(wanted.size());}
#endif
   if(prefill)sort(wanted.begin(),wanted.end(),[&](int a,int b){return experts[a].off<experts[b].off;});
   if(early_drop)stage.wait();
#ifdef LAMQ_PROFILE
   io_counts.miss+=wanted.size();
   for(int e:wanted)io_counts.bytes+=experts[e].length;
#endif
#ifdef LAMQ_V16
   if(!wanted.empty()||previous)stage.launch(cold.fd,experts.data(),wanted,previous,retained.slots.data());
#else
   stage.launch(cold.fd,experts.data(),wanted,previous);
#endif
  } else if(verifying&&t>1){
   for(int r=0;r<t;r++){
    int m=cache.access(experts.data(),ids.data()+8*r,cold.fd);
    for(int j=0;j<8;j++)if(m&(1<<j))misses[ids[8*r+j]]=1;
   }
  }
  if(!stream&&!cache.limit&&previous)previous->discard();
  previous=&cold;
  met.access+=now()-at;at=now();
  Vec out=shared(x),rot=x;met.shared+=now()-at;
  auto signs=pack["exp.gu.s_in"].as<int8_t>();
  for(int r=0;r<t;r++)for(int i=0;i<2048;i++)rot[r*2048+i]*=signs[i];
  fwht(rot.data(),t,2048);
  // One scratch tile per caller, shared across layers. Large prefills
  // get a temporary allocation so that decode never holds the prefill arena.
  static thread_local ExpertBuffers tile;
  auto& buf=tiled?tile:scratch();
  buf.ensure(total);
  auto &a=buf.a,&b=buf.b,&c=buf.c,&sg=buf.sg;
  vector<Job> jobs(2*total);int count=8,ready=0;
  auto unpack_signs=[&](int begin,int end){
#ifdef LAMQ_V16
   if(t>1)return; // consume packed signs directly in the activation
#endif
   for(int i=begin;i<end;i++){
    auto &e=experts[ids[order[i]]];auto dst=sg.data()+i*512;
    for(int j=0;j<512;j+=16){
     if(e.length){
      uint16_t mask;memcpy(&mask,e.signs+j/8,2);
      _mm512_storeu_ps(dst+j,_mm512_mask_blend_ps(mask,_mm512_set1_ps(-1.f),_mm512_set1_ps(1.f)));
     }else _mm512_storeu_ps(dst+j,_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(e.signs+j)))));
    }
   }
  };
  int done=0,offset=0;
  auto finish=[&](int first,int num,int begin,int end){
   // Keep both products and the sigmoid in exactly the same FP order
   // as the separate activation / scaling loops. Every row has 512 lanes.
   const auto one=_mm512_set1_ps(1.f);
   for(int i=begin;i<end;i++)for(int j=0;j<512;j+=16){
    const auto gate=_mm512_loadu_ps(b.data()+i*1024+j);
    const auto up=_mm512_loadu_ps(b.data()+i*1024+512+j);
#ifdef LAMQ_V16
    __m512 sign;
    if(t==1)sign=_mm512_loadu_ps(sg.data()+i*512+j);
    else{
     const auto& e=experts[ids[order[i]]];
     if(e.length){
      uint16_t mask;memcpy(&mask,e.signs+j/8,2);
      sign=_mm512_mask_blend_ps(mask,_mm512_set1_ps(-1.f),one);
     }else sign=_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(e.signs+j))));
    }
#else
    const auto sign=_mm512_loadu_ps(sg.data()+i*512+j);
#endif
    auto rate=one/(one+_ZGVeN16v_expf(_mm512_min_ps(-gate,_mm512_set1_ps(88.f))));
    _mm512_storeu_ps(c.data()+i*512+j,(gate*rate)*(up*sign));
   }
   fwht(c.data()+begin*512,end-begin,512);
   at=now();(!tiled&&t>1?ppgroup:verifying&&t>1?batchgroup:grouped)(c.data(),a.data(),jobs.data()+total+first,num,2048,512);
   double dt=now()-at;met.dn+=dt;met.group+=dt;
  };
  if(t==1){
   at=now();check(!access8(experts.data(),ids.data(),jobs.data(),sg.data(),mask),"access8");met.access+=now()-at;
   if(expanded.cap)expanded.observe(index,experts.data(),ids.data(),jobs.data(),sg.data());
  }else{
   stable_sort(order.begin(),order.end(),[&](int i,int j){return stream&&bool(slot[ids[i]])!=bool(slot[ids[j]])?!slot[ids[i]]:ids[i]<ids[j];});
   vector<i64> req;count=0;
   for(int i=0;i<total;){
    int e=ids[order[i]],j=i+1;while(j<total&&ids[order[j]]==e)++j;
    auto& z=experts[e];if(!verifying)cache.retain(z);
    jobs[count]={z.gu,z.gs,z.gl,z.g,i,j-i};jobs[total+count]={z.dn,z.ds,z.dl,z.d,i,j-i};
    if(stream){
#ifdef LAMQ_PROFILE
     if(z.length)++io_counts.unique;
#endif
#ifdef LAMQ_V16
     if(!slot[e])ready++;
#else
     if(!z.length)ready++;
#endif
    }else if(z.length&&(!verifying||misses[e]))req.insert(req.end(),{z.off,z.length,(i64)z.gu});
    ++count;i=j;
   }
   if(!req.empty()){
    at=now();
    if(verifying)check(!populate_jobs(req.data(),req.size()/3),"verify read");
    else check(!issue(cold.fd,req.data(),req.size()/3,nullptr,1),"reading experts");
    met.access+=now()-at;
   }
   for(int i=0;i<total;i++)copy_n(rot.data()+(order[i]/8)*2048,2048,a.data()+i*2048);
#ifdef LAMQ_V16
   // If staging already finished, issue one GU and one down projection
   // over the entire tile. Otherwise overlap the ready part with the reader.
   if(stream&&!prefill&&ready&&ready<count&&stage.complete())ready=0;
#endif
   if(stream){
    if(ready){
     at=now();(prefill?ppgroup:batchgroup)(a.data(),b.data(),jobs.data(),ready,1024,2048);
     met.gu+=now()-at;met.group+=now()-at;
#ifdef LAMQ_V14
     // During MTP verification, finish the ready projections before the
     // I/O fence only when there is a cold tail to overlap.
     static const bool overlap=env("V14_OVERLAP","1")=="1";
#ifdef LAMQ_V16
     if(prefill||(overlap&&ready<count&&!stage.complete())){
#else
     if(prefill||(overlap&&ready<count)){
#endif
#else
     if(prefill){
#endif
      // Hot and cold groups have disjoint output rows. Finish the hot
      // rows while the file reader brings the cold rows into memory.
      done=ready;offset=ready<count?jobs[ready].first:total;
      unpack_signs(0,offset);finish(0,ready,0,offset);
     }
    }
    at=now();stage.wait();met.access+=now()-at;
#ifdef LAMQ_V16
    retained.publish(experts.data(),wanted);
#endif
#ifdef LAMQ_PROFILE
    io_counts.barrier+=now()-at;
#endif
   }
   unpack_signs(offset,total);
  }
  if(t==1)for(int i=0;i<total;i++)copy_n(rot.data()+(order[i]/8)*2048,2048,a.data()+i*2048);
  if(verifying)for(int idx=0;idx<count;idx++){met.groups[jobs[idx].k][jobs[idx].t]+=2;met.groups[jobs[total+idx].k][jobs[total+idx].t]++;}
  at=now();if(count>ready)(!tiled&&t>1?ppgroup:verifying&&t>1?batchgroup:grouped)(a.data(),b.data(),jobs.data()+ready,count-ready,1024,2048);met.gu+=now()-at;met.group+=now()-at;
  if(done<count)finish(done,count-done,offset,total);
  at=now();
  if(early_drop&&stream&&!prefill&&!wanted.empty()){
   stage.launch(cold.fd,experts.data(),{},&cold); previous=nullptr;
  }else if(stream&&wanted.empty())previous=nullptr;
  cache.prune();met.access+=now()-at;
  vector<int> inv(total);for(int i=0;i<total;i++)inv[order[i]]=i;
  for(int i=0;i<t;i++){
#ifdef LAMQ_V16
   // Keep the router's original eight-term order without a 2048-float temporary.
   for(int j=0;j<2048;j+=16){
    auto sum=_mm512_setzero_ps();
    for(int k=8*i;k<8*i+8;k++){
     auto row=_mm512_load_ps(a.data()+inv[k]*2048+j);
     sum+=row*_mm512_set1_ps(probs[k]);
    }
    auto dst=out.data()+i*2048+j;
    _mm512_store_ps(dst,_mm512_load_ps(dst)+sum);
   }
#else
   alignas(64) float acc[2048]={};
   for(int j=8*i;j<8*i+8;j++){
    auto src=a.data()+inv[j]*2048;for(int l=0;l<2048;l++)acc[l]+=src[l]*probs[j];
   }
   for(int j=0;j<2048;j++)out[i*2048+j]+=acc[j];
#endif
  }
  return out;
 }
 void forward(Vec&x,const Vec&emb,int pos,const Vec&rot,Mapping*&prev){
  if(index==1)apply_ple(x,emb);
  double st=now();Vec gate;auto y=hc(x,"attn",gate);
  auto z=index%4==3?attention(y,pos,rot):recurrent(y);mix(x,z,gate);
  y=hc(x,"mlp",gate);met.attention+=now()-st;st=now();z=moe(y,prev);mix(x,z,gate);met.moe+=now()-st;
 }
};
