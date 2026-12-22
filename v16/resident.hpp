#pragma once
// The VM can evict file-backed mappings between rounds. Retain a bounded
// anonymous copy of the most requested cold blocks, bit for bit. Reader
// threads fill each slot once. Only the owner publishes it after the fence.
struct Retained {
 array<Byte*,256> slots{};
 Byte* arena=nullptr;
 size_t used=0;
 static size_t allowance(){
  static const size_t bytes=[]{
   auto tier=env("V16_TIER","3");
   check(tier=="3"||tier=="4"||tier=="6","V16_TIER must be 3, 4 or 6");
   size_t mib=tier=="3"?0:tier=="4"?912:2432;
   return (mib<<20)/40;
  }();
  return bytes;
 }
 ~Retained(){if(arena)munmap(arena,allowance());}
 void assign(int layer,const Expert* tab,const IDs& wanted,bool prefill){
  if(used+786432>allowance()||wanted.empty())return;
  if(!arena){
   auto p=mmap(nullptr,allowance(),PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
   check(p!=MAP_FAILED,"expert cache mmap");
   arena=static_cast<Byte*>(p);madvise(p,allowance(),MADV_HUGEPAGE);
  }
  IDs sorted=wanted;
  auto frequency=[&](int i){return met.ppf[layer*256+i];};
  stable_sort(sorted.begin(),sorted.end(),[&](int a,int b){return frequency(a)>frequency(b);});
  for(int i:sorted){
   auto& e=tab[i];
   const size_t n=(e.length+4095)&~size_t(4095);
   // Leave capacity for early generation and later layers.
   if(prefill&&frequency(i)<2&&used>=allowance()*3/4)break;
   if(n+used>allowance())continue;
   check(!slots[i]&&e.length>0,"duplicate retained expert");
   slots[i]=arena+used;used+=n;
  }
 }
 void publish(Expert* tab,const IDs& wanted){
  if(!arena)return;
  for(int i:wanted)if(const Byte* a=slots[i]){
   auto& e=tab[i];
   auto b=a+e.g*262144,c=b+2048,d=c+e.d*131072;
   e.gu=a;e.gs=reinterpret_cast<const Half*>(b);e.dn=c;
   e.ds=reinterpret_cast<const Half*>(d);e.signs=d+4096;
  }
 }
};
