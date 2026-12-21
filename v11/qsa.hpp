#pragma once
#include "math.hpp"
#include "kv8.hpp"
#include <cerrno>
#include <climits>
#include <sys/statvfs.h>

// Bounds include the output reservation. Only a prompt tile is materialized.
// Linux backs the optional shared mapping with unlinked, preallocated files.
inline int context_cap=0;
inline string kv_dir;
inline double qsa_time=0, attention_time=0;
inline long long sparse_queries=0;
struct KV {
 float *base=nullptr,*keys=nullptr,*vals=nullptr;
 int used=0,capacity=0;
 size_t bytes=0;
 bool disk=false,quant=false;
 Head8 *k8=nullptr,*v8=nullptr;
 KV()=default;KV(const KV&)=delete;
 ~KV(){if(base)munmap(base,bytes);}
 void open(int n){
  check(!base&&n>0&&n<=kv_limit,"KV reservation");
  quant=int8_kv;capacity=n;bytes=size_t(n)*kv_row_bytes(quant);disk=!kv_dir.empty();
  int fd=-1;
  if(disk){
   string name=kv_dir+"/lamq-kv-XXXXXX";
   fd=mkstemp(name.data());check(fd>=0,"cannot create KV scratch in "+kv_dir);
   if(unlink(name.c_str())){close(fd);throw runtime_error("KV unlink");}
   int e;do{e=posix_fallocate(fd,0,bytes);}while(e==EINTR);
   if(e){close(fd);throw runtime_error("KV reserve failed, check free space on "+kv_dir+" ("+strerror(e)+")");}
  }
  void *p=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,disk?MAP_SHARED:MAP_ANONYMOUS|MAP_PRIVATE,fd,0);
  if(fd>=0)close(fd);
  check(p!=MAP_FAILED,"KV mapping");
  base=static_cast<float*>(p);
  if(quant){k8=::new(p) Head8[size_t(n)*4];v8=k8+2*n;}
  else{keys=base;vals=base+size_t(n)*512;}
  if(disk)madvise(p,bytes,MADV_RANDOM);
 }
 void append(int start,const Vec& k,const Vec& v){
  check(start==used&&k.size()==v.size()&&k.size()%512==0&&size_t(start)+k.size()/512<=size_t(capacity),"KV append");
  double begin=now();
  if(quant){
   int rows=int(k.size()/256);
   auto one=[&](int i){k8[2*start+i].encode(k.data()+256*i);v8[2*start+i].encode(v.data()+256*i);};
   if(rows>=32)head_jobs((rows+7)/8,[&](int j){for(int i=j*8;i<min(rows,j*8+8);i++)one(i);});
   else for(int i=0;i<rows;i++)one(i);
  }else{
   copy(k.begin(),k.end(),keys+size_t(start)*512);
   copy(v.begin(),v.end(),vals+size_t(start)*512);
  }
  used+=k.size()/512;
  cache_write_s+=now()-begin;
 }
 void rewind(int end){check(end>=0&&end<=used&&used-end<=3,"KV rollback");used=end;}
 void release(){
  // Dropping the PTEs of a shared mapping never drops its file contents.
  if(disk)check(!madvise(base,bytes,MADV_DONTNEED),"KV release");
 }
};

constexpr int BUDGET=2048,GROUP=4,KEEP=BUDGET/GROUP;
struct Selection {int n;int tokens[BUDGET+3];};
inline void rotate64(float* a,const float* c){
 for(int j=0;j<32;j++){
  float u=a[j],v=a[j+32];a[j]=u*c[j]-v*c[j+32];a[j+32]=u*c[j+32]+v*c[j];
 }
}
struct QSA {
 Linear index;
 Vec qnorm,knorm,compressed;
 // A rollback loses at most three rows. Keep the three preceding rows
 // as well, so that an incomplete group can always be rebuilt.
 alignas(64) float raw[8][128]{},phase[8][64]{};
 void load(Store& s,const string& p,int cap){
  index.dense(s[p+"index_qk_proj.weight"]);
  qnorm=values(s[p+"q_layernorm.weight"]);knorm=values(s[p+"k_layernorm.weight"]);
  check(index.n==2048&&index.m==640&&qnorm.size()==128&&knorm.size()==128,"indexer shape");
#ifdef LAMQ_V15
  // A short conversation never reads future groups. Reserve address space
  // for the same context limit, touching pages only as groups are formed.
  compressed.reserve(size_t(cap/4)*128);
#else
  compressed.resize(size_t(cap/4)*128);
#endif
 }
 void ingest(int start,Vec& projected,const Vec& rot){
  const int t=projected.size()/640;
#ifdef LAMQ_V15
  const size_t rows=size_t((start+t)/4)*128;
  check(rows<=compressed.capacity(),"QSA capacity");
  if(rows>compressed.size())compressed.resize(rows);
#endif
  check(projected.size()==size_t(t)*640&&rot.size()==size_t(t)*64&&size_t((start+t)/4)*128<=compressed.size(),"QSA shape");
  for(int i=0;i<t;i++){
   int pos=start+i,r=pos&7;
   auto row=projected.data()+i*640;
   copy_n(row+512,128,raw[r]);
   if(pos%4==0)copy_n(rot.data()+64*i,64,phase[r]);
   if(pos%4==3){
    int first=r-3;float* mean=compressed.data()+(pos/4)*128;
    for(int j=0;j<128;j++)mean[j]=((raw[first][j]+raw[first+1][j])+(raw[first+2][j]+raw[first+3][j]))*.25f;
    unit_inplace(mean,128);
    for(int j=0;j<128;j++)mean[j]*=1.f+knorm[j];
    rotate64(mean,phase[first]);
   }
   if(pos+1>BUDGET)for(int h=0;h<4;h++){
    auto q=row+h*128;unit_inplace(q,128);
    for(int j=0;j<128;j++)q[j]*=1.f+qnorm[j];
    rotate64(q,rot.data()+64*i);
   }
  }
 }
 // Rank completed groups with ReLU followed by summation over heads.
 // Nonnegative float bits are monotone. Equal scores prefer earlier groups.
 void select(const float *iq,int seen,Selection& out)const{
  if(seen<=BUDGET){out.n=seen;iota(out.tokens,out.tokens+seen,0);return;}
  const int g=seen/4;
  static thread_local vector<uint64_t> rank;
  rank.resize(g);
  for(int j=0;j<g;j++){
   auto p=compressed.data()+j*128;
   float score=0;
   for(int h=0;h<4;h++)score+=max(0.f,dot(iq+h*128,p,128));
   uint32_t bits;memcpy(&bits,&score,4);
   rank[j]=(uint64_t(bits)<<32)|~uint32_t(j);
  }
  if(g>KEEP)nth_element(rank.begin(),rank.begin()+KEEP,rank.end(),greater<uint64_t>());
  sort(rank.begin(),rank.begin()+KEEP,greater<uint64_t>());
  for(int j=0;j<KEEP;j++){
   int id=int(~uint32_t(rank[j]));
   for(int u=0;u<4;u++)out.tokens[j*4+u]=id*4+u;
  }
  out.n=BUDGET;
  for(int j=g*4;j<seen;j++)out.tokens[out.n++]=j;
 }
};
#include "attend8.hpp"
template<int H> inline void attend_rows(const KV& kv,const float *q,float *out,int head,const Selection& pick){
 if(kv.quant){attend8<H>(kv,q,out,head,pick);return;}
 alignas(64) float scores[H][BUDGET+16];
 int off=256*(head/8);
 for(int j=0;j<pick.n;j++){
  const float* k=kv.keys+size_t(pick.tokens[j])*512+off;
  for(int h=0;h<H;h++)scores[h][j]=dot(q+h*256,k,256)*(1.f/16);
 }
 for(int h=0;h<H;h++)probabilities(scores[h],pick.n);
 for(int j=0;j<pick.n;j++){
  const float* v=kv.vals+size_t(pick.tokens[j])*512+off;
  for(int h=0;h<H;h++){
   float* a=out+h*256;
   auto alpha=_mm512_set1_ps(scores[h][j]);
   for(int l=0;l<256;l+=16)_mm512_storeu_ps(a+l,_mm512_fmadd_ps(alpha,_mm512_loadu_ps(v+l),_mm512_loadu_ps(a+l)));
  }
 }
}
