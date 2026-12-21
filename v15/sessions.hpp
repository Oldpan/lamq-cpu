#pragma once
#include <list>

// Keep the active conversation in the model. Only on a session switch
// do we materialize private copies of the populated FP32 KV and QSA rows.
// Prefix owns the recurrent state, short history, partial group and logits.
struct Sessions {
 struct Parked {
  string key;
  Prefix prefix;
  Vec rows;
  size_t cost=0;
 };
 size_t slots, budget, bytes=0;
 list<Parked> lru;
 string active;
 IDs live;
 explicit Sessions():slots(stoul(env("V15_SESSIONS","3"))),
                     budget(stoul(env("V15_PARK_MIB","160"))){
  check(slots>=1&&slots<=64&&budget<=4096,"invalid session limits");
  budget<<=20;
 }
 void clear(){lru.clear();live.clear();active.clear();bytes=0;}
 bool matches(const IDs& seq)const{
  // No saved final logits. An exact replay must use the prefill snapshot.
  return !live.empty()&&live.size()<seq.size()&&equal(live.begin(),live.end(),seq.begin());
 }
 static size_t rowSize(int n){return size_t(n)*1024+size_t(n/4)*128;}
 static size_t floats(int n){return 10*rowSize(n)+rowSize(n-1);}
 static void transfer(Model& m,Draft& d,Parked& p,bool store){
  int n=p.prefix.ids.size();
  if(store)p.rows.resize(floats(n));
  check(n>=2&&p.rows.size()==floats(n),"invalid snapshot size");
  float* ptr=p.rows.data();
  auto block=[&](float* liveData,size_t count){
   if(store)copy_n(liveData,count,ptr);else copy_n(ptr,count,liveData);
   ptr+=count;
  };
  auto layer=[&](Layer& l,int used){
   check(!l.kv.quant&&l.kv.keys&&l.kv.vals&&used<=l.kv.capacity,"expected FP32 KV");
   if(store)check(l.kv.used>=used,"short KV snapshot");
   block(l.kv.keys,size_t(used)*512);
   block(l.kv.vals,size_t(used)*512);
   // The same worker created this slot. Its per-layer high water mark
   // never shrinks, including after a speculative rewind or a reset.
   check(l.qsa.compressed.size()>=size_t(used/4)*128,"short QSA snapshot");
   if(used>=4)block(l.qsa.compressed.data(),size_t(used/4)*128);
   if(!store)l.kv.used=used;
  };
  for(int i=3;i<40;i+=4)layer(m.layers[i],n);
  layer(d.l,n-1);
  check(ptr==p.rows.data()+p.rows.size(),"snapshot size");
 }
 static size_t cost(const Prefix& p){
  size_t total=sizeof(Parked)+p.ids.capacity()*sizeof(int)+256;
  size_t f=floats(p.ids.size())+p.hidden.capacity()+p.logits.capacity()+p.frame.pixels.capacity();
  for(const auto& l:p.layers)f+=l.state.capacity()+l.conv.capacity()+l.ple.capacity();
  return total+f*sizeof(float);
 }
 void select(const string& key,Model& m,Draft& d,Prefix& saved){
  if(active==key)return;
  // Remove the requested slot before eviction: A,B,A must hit with two slots.
  list<Parked> hit;
  for(auto it=lru.begin();it!=lru.end();++it)if(it->key==key){
   bytes-=it->cost;hit.splice(hit.begin(),lru,it);break;
  }
  if(slots>1&&budget&&!saved.ids.empty()){
   if(!live.empty()){
    check(live.size()==size_t(m.pos),"live session length");
    // The incoming image belongs to the new request. Live chat is text-only.
    Frame incoming=move(m.frame);m.frame=Frame{};
    saved.save(m,d,live,{});m.frame=move(incoming);
   }
   const auto size=cost(saved);
   if(size<=budget){
    while(!lru.empty()&&(lru.size()>=slots-1||bytes+size>budget)){
     bytes-=lru.back().cost;lru.pop_back();
    }
    auto& out=lru.emplace_front();
    out.key=active;out.prefix=move(saved);out.cost=size;
    transfer(m,d,out,true);bytes+=size;
   }
  }
  live.clear();active=key;
  if(hit.empty())saved=Prefix{};
  else{
   transfer(m,d,hit.front(),false);
   saved=move(hit.front().prefix);
  }
 }
};
