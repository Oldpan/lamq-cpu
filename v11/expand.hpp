#pragma once
// Cache recurrent experts using the exact FP32 values returned by the original
// trellis lookup. Scales are stored separately to keep the operation order.
extern "C" void materialize(const Job*, const Job*, float*);
struct Expanded {
 static constexpr size_t slot=12ULL<<20;
 struct Meta {Half gs[1024],ds[2048];int8_t signs[512];};
 unique_ptr<Meta[]> extra;Byte* data=nullptr;
 int cap=0,used=0,hits=0,total=0;
 double setup=0;
 void reserve(int mib){
  check(mib>=0&&mib<=4096,"expand size");cap=mib/12;
  if(!cap)return;
  check(memory_kb("MemAvailable")>i64(mib+1024)*1024,"insufficient available memory for expansion");
  extra=make_unique<Meta[]>(cap);
  data=(Byte*)mmap(nullptr,cap*slot,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  check(data!=MAP_FAILED,"expand mmap");madvise(data,cap*slot,MADV_HUGEPAGE);
 }
 // Called only after the current expert weights have been read. The first
 // invocation still computes from the packed codes, so no prepass is needed.
 void observe(int layer,Expert*tab,const i64* ids,Job* jobs,float* sg){
  total+=8;
  for(int i=0;i<8;i++){
   auto &e=tab[ids[i]];int key=layer*256+ids[i];
   if(e.g==32){++hits;continue;}
   if(used==cap||met.tgf[key]<4)continue;
   double t=now();
   auto& meta=extra[used];auto ptr=data+slot*used++;
   memcpy(meta.gs,e.gs,sizeof(meta.gs));memcpy(meta.ds,e.ds,sizeof(meta.ds));
   for(int j=0;j<512;j++)meta.signs[j]=int8_t(sg[512*i+j]);
   materialize(jobs+i,jobs+i+8,(float*)ptr);
   e={ptr,meta.gs,nullptr,32,ptr+(8u<<20),meta.ds,nullptr,32,(const Byte*)meta.signs,0,0};
   setup+=now()-t;
  }
 }
 ~Expanded(){if(data&&data!=MAP_FAILED)munmap(data,slot*cap);}
} expanded;
