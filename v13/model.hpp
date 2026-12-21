#pragma once
#include "../v11/token.hpp"
#include "../v11/layer.hpp"
#include "image-positions.hpp"
struct Model {
 Frame frame;
 Store lut,steer,embed,head;array<Layer,40> layers;
 PLE ngram;Linear down,up;Vec norm;vector<pair<const int*,Linear>> out;int pos=0,threads;
 Mapping* prev=nullptr;
 Model(int threads):threads(threads){
  Object meta(root+"manifest.json");check(meta["tier"].str()=="lamq_3p5gb_split_v062","wrong checkpoint");
  lut.read(hot+"luts.safetensors");steer.read(hot+"steering.safetensors");
  initialize(lut["rtr2"].as<float>(),lut["rtr3"].as<float>(),lut["rtr4"].as<float>());
  for(int i=0;i<256;i++)check(lut["lm8"].as<float>()[i]==-lut["lm8"].as<float>()[255-i],"lm8 symmetry");
  for(int i=0;i<40;i++){layers[i].load(i,steer,lut);}
  ngram.load(lut,steer);embed.read(root+"embed_packed.safetensors",false);head.read(hot+"head_packed.safetensors");
  Object h(root+"head_meta.json");auto buckets=h["buckets"];
  for(int i=0;i<buckets.size();i++){
   auto item=buckets.at(i);string p="b"+to_string(item["bucket"].val())+".";
   Linear f;f.load(head,p,item["fmt"].str(),lut);out.emplace_back(head[p+"rows"].as<int>(),f);
  }
  string base="model.language_model.hyper_connection_mixer.";
  norm=values(steer[base+"hc_norm.weight"]);
  down.dense(steer[base+"input_mix_weight_down.weight"]);up.dense(steer[base+"input_mix_weight_up.weight"]);steer.discard();malloc_trim(0);
 }
 ~Model(){stage.stop();pool_stop();}
 Vec hidden;
 int previous1=0,previous2=0;
 void commit(const IDs& inputs,int keep){
  int t=inputs.size();
  check(keep>=1&&keep<=t,"commit range");
  if(keep<t){
   pos-=t-keep;
   for(auto& l:layers)l.rollback(keep,pos);
   ngram.prev1=previous1;ngram.prev2=previous2;
   for(int i=0;i<keep;i++){
    ngram.prev2=inputs[i]==248044?248044:ngram.prev1;ngram.prev1=inputs[i];
   }
  }
  hidden.resize(8192*keep);
 }
 Vec embeddings(const IDs& ids,int start)const{
  Vec x(ids.size()*2048);
  auto rows=embed["row_to_local"].as<int>();auto dense=embed["b0.dense"].as<uint16_t>();
  for(int i=0;i<int(ids.size());i++){
   if(frame.within(start+i)){copy_n(frame.embedding(start+i),2048,x.data()+i*2048);continue;}
   int row=rows[ids[i]];for(int j=0;j<2048;j++)x[i*2048+j]=bf16(dense[row*2048+j]);
  }
  return x;
 }
 Vec project(const Vec& y) const{
  int t=y.size()/2048;
  Vec logits(248320*t);
  for(auto &[keys,lin]:out){
   auto r=lin(y);
   for(int j=0;j<t;j++)for(int i=0;i<lin.m;i++)logits[j*248320+keys[i]]=r[j*lin.m+i];
  }
  return logits;
 }
 Vec forward(const IDs& ids,bool verify=false,bool last=true){
  verifying=verify;previous1=ngram.prev1;previous2=ngram.prev2;
  int t=ids.size();check(t>0&&pos+t<=context_cap,"context");
  if(t==1&&tiled)pool_start(threads);
  Vec x(t*8192),rot(t*64);
  auto map=embed["row_to_local"].as<int>();auto dense=embed["b0.dense"].as<uint16_t>();
  for(int i=0;i<t;i++){
   int row=map[ids[i]];auto d=x.data()+i*8192;
   if(frame.within(pos+i))copy_n(frame.embedding(pos+i),2048,d);
   else for(int j=0;j<2048;j++)d[j]=bf16(dense[row*2048+j]);
   for(int j=1;j<4;j++)copy_n(d,2048,d+j*2048);
   for(int j=0;j<32;j++){
    float phase=float(frame.rope(pos+i,j))*(1.f/powf(10000000.f,j/32.f));
    rot[64*i+j]=cosf(phase);rot[64*i+j+32]=sinf(phase);
   }
  }
  double at=now();auto emb=ngram.lookup(ids);met.lookup+=now()-at;for(auto& l:layers)l.forward(x,emb,pos,rot,prev);pos+=t;
  if(!tiled){Layer::scratch()={};if(prev&&!cache.limit){prev->discard();prev=nullptr;}}
  at=now();hidden=move(x);
  if(!last)return {};
  Vec z(hidden.end()-(verify?t:1)*8192,hidden.end());
  normalize(z,norm.data(),8192);Vec a=down(z);activate(a,true,.25f);auto b=up(a);activate(b,false);
  auto y=blend(z,b);auto logits=project(y);verifying=false;
  met.head+=now()-at;
  // Fence the last background release before a single-token fallback,
  // rollback, or returning the final token to the caller.
  if(verify&&early_drop&&staged&&!cache.limit)stage.wait();
  return logits;
 }
};
long cold_reset(){
 long bytes=0;
 auto clear=[&](string path){
  Mapping f;f.openfile(path);check(!posix_fadvise(f.fd,0,0,POSIX_FADV_DONTNEED),"clear pages");
  vector<Byte> v((f.size+4095)/4096);check(!mincore((void*)f.p,f.size,v.data()),"mincore");
  for(auto x:v)bytes+=4096*(x&1);
 };
 for(int i=0;i<40;i++)clear(root+prefix(i)+"_cold.bin");
 for(string s:{"ple_ngram.bin","ple_ngram_index.bin","embed_packed.safetensors"})clear(root+s);
 return bytes;
}
template<class T>void printlist(ostream&f,const vector<T>& a){
 f<<'[';for(size_t i=0;i<a.size();i++)f<<(i?",":"")<<a[i];f<<']';
}
