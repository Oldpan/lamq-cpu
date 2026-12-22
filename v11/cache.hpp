#pragma once
#include "base.hpp"
#include <list>
// Single-owner LRU of file mappings. Pages remain reclaimable by Linux.
struct ExpertCache {
 struct Entry {const Byte *addr; size_t length;};
 list<Entry> order;
 using It=list<Entry>::iterator;
 unordered_map<const Byte*,It> index;
 size_t used=0,limit=0;
 long repeat=0,requests=0,disk_size=0;
 void retain(const Expert& e){
  if(!e.length||!limit)return;
  auto p=index.find(e.gu);
  if(p!=index.end()){order.splice(order.begin(),order,p->second);return;}
  size_t n=(e.length+4095)&~size_t(4095);
  order.push_front({e.gu,n});index[e.gu]=order.begin();used+=n;
 }
 void prune(){
  while(used>limit){
   const auto &e=order.back();
   if(madvise((void*)e.addr,e.length,MADV_DONTNEED))throw runtime_error("cache discard");
   used-=e.length;index.erase(e.addr);order.pop_back();
  }
 }
 int access(const Expert *tab,const i64* ids,int fd,Byte* const* retained=nullptr){
  int mask=0;
  for(int i=0;i<8;i++){
   auto& e=tab[ids[i]];if(!e.length||(retained&&retained[ids[i]]))continue;
   requests++;disk_size+=e.length;
   if(limit&&index.count(e.gu)){repeat++;retain(e);continue;}
   mask|=1<<i;
   posix_fadvise(fd,e.off,e.length,POSIX_FADV_WILLNEED);
   retain(e);
  }
  return mask;
 }
} cache;
long io_blocks(){rusage u;getrusage(RUSAGE_SELF,&u);return u.ru_inblock;}
long memory_kb(const string&key){
 ifstream f("/proc/meminfo");string name;long x;
 while(f>>name>>x){if(name==key+":")return x;f.ignore(1024,'\n');}
 return -1;
}
long cached_expert_pages(){
 long res=0;
 for(int i=0;i<40;i++){
  Mapping f;f.openfile(root+prefix(i)+"_cold.bin");
  vector<Byte> v((f.size+4095)/4096);
  check(!mincore((void*)f.p,f.size,v.data()),"mincore");
  for(auto x:v)res+=4096*(x&1);
 }
 return res;
}
struct Meter {
 long groups[5][5]={};double recurrent=0,gu=0,dn=0,group=0,access=0,moe=0,shared=0,attention=0,pre=0,post=0,head=0,lookup=0;
 array<int,10240> ppf{},tgf{};
 void reset(){memset(groups,0,sizeof(groups));gu=dn=recurrent=0;group=access=moe=shared=attention=pre=post=head=lookup=0;}
} met;
