#define mm original_mat
#define delta original_delta
#define grouped original_group
#define fwht original_fwht
#include "../kernel.cpp"
#undef mm
#undef delta
#undef grouped
#undef fwht
#include <algorithm>
#include <unistd.h>
#include <sys/mman.h>
#include <fcntl.h>

#include "pair.h"
#include "dispatch.h"
#include "work.h"
#ifndef GRAIN
#define GRAIN 64
#endif
// Exact, sign-symmetric Lloyd-Max table lookups: four pairs of byte tables.
// Each output lane contains the original FP32 bits, without fp16 rounding.
struct LM8 {
 I table[8], perm;
 void init(const float *lut){
  alignas(64) B bytes[4][128],shuffle[64];
  for(int i=0;i<128;++i) for(int j=0;j<4;++j)
    bytes[j][i]=((const B*)lut)[4*i+j];
  for(int i=0;i<64;++i)shuffle[i]=(i%4)+(i%16)/4*16+(i/16)*4;
  perm=_mm512_load_si512(shuffle);
  for(int j=0;j<8;++j)table[j]=_mm512_load_si512(((const B*)bytes)+j*64);
 }
 inline void get(const B *p,F &w0,F &w1,F &w2,F &w3)const{
  I raw=_mm512_permutexvar_epi8(perm,_mm512_loadu_si512(p));
  I idx=_mm512_min_epu8(raw,raw^_mm512_set1_epi32(-1));
  I a=_mm512_permutex2var_epi8(table[0],idx,table[1]);
  I b=_mm512_permutex2var_epi8(table[2],idx,table[3]);
  I c=_mm512_permutex2var_epi8(table[4],idx,table[5]);
  I d=_mm512_permutex2var_epi8(table[6],idx,table[7]) ^ (raw&_mm512_set1_epi8(-128));
  I l0=_mm512_unpacklo_epi8(a,b),l1=_mm512_unpackhi_epi8(a,b),h0=_mm512_unpacklo_epi8(c,d),h1=_mm512_unpackhi_epi8(c,d);
  w0=_mm512_castsi512_ps(_mm512_unpacklo_epi16(l0,h0));
  w1=_mm512_castsi512_ps(_mm512_unpackhi_epi16(l0,h0));
  w2=_mm512_castsi512_ps(_mm512_unpacklo_epi16(l1,h1));
  w3=_mm512_castsi512_ps(_mm512_unpackhi_epi16(l1,h1));
 }
};
#include "lm.h"
template<int K> struct Packed {
 Plane<K> plane;
 LM8 lm8;
 void init(const float* p){
  if constexpr(K==8)lm8.init(p);
  else if constexpr(K==5||K==6)plane.init(p);
 }
 inline void get(const B *p,int j,int n,F& a,F& b,F& c,F& d) const{
  if constexpr(K<5){
   const B *s=p+(n-j-64)*K/8;
   a=fourpair<K>(s+6*K,j!=0); b=fourpair<K>(s+4*K,1);
   c=fourpair<K>(s+2*K,1); d=fourpair<K>(s,1);
  }else if constexpr(K==8)lm8.get(p+j,a,b,c,d);
  else if constexpr(K==5||K==6)plane.get(p+(j/8)*K,a,b,c,d);
  else if constexpr(K==17||K==16){
   Format<K> f(nullptr);a=f.get(p,j,n);b=f.get(p,j+16,n);c=f.get(p,j+32,n);d=f.get(p,j+48,n);
  }
 }
};
template<int K> inline void rows(const Packed<K>& f,const float *x,float *y,const B* data,const _Float16* sc,int n,int lo,int hi){
 int stride=n*(K==17?16:K)/8;
 for(int i=lo;i<hi;++i){
  const B* p=data+i*stride;
  F a=_mm512_setzero_ps(),b=a,c=a,d=a;
  for(int j=0;j<n;j+=64){
   F w0,w1,w2,w3;
   f.get(p,j,n,w0,w1,w2,w3);
   a=_mm512_fmadd_ps(w0,_mm512_loadu_ps(x+j),a);
   b=_mm512_fmadd_ps(w1,_mm512_loadu_ps(x+j+16),b);
   c=_mm512_fmadd_ps(w2,_mm512_loadu_ps(x+j+32),c);
   d=_mm512_fmadd_ps(w3,_mm512_loadu_ps(x+j+48),d);
  }
  F first,second;
  // The original GCC-14 CPU build reduces RTR accumulators in a+d,b+c order.
  if constexpr(K<5){first=a+d;second=b+c;}else{first=a+b;second=c+d;}
  asm("" : "+v"(first),"+v"(second));
  y[i]=_mm512_reduce_add_ps(first+second)*(sc?float(sc[i]):1.f);
 }
}
template<int K> void vec(const float* x,float* y,const B* data,const _Float16* sc,const float* lut,int m,int n){
 Packed<K> f;f.init(lut);
 int chunk=std::max(8,(((m+23)/24)+7)&~7);
#ifdef LAMQ_V16
 if(m>=2048)chunk=std::max(8,(((m+79)/80)+7)&~7);
#endif
 work::launch((m+chunk-1)/chunk,[&](int i){
  rows(f,x,y,data,sc,n,i*chunk,std::min((i+1)*chunk,m));
 });
}
#include "prefill.h"
extern "C" void mm(const float* x,float* y,const B* data,const _Float16* sc,const float* lut,int t,int m,int n,int k){
 if(t!=1){pp_mat(x,y,data,sc,lut,t,m,n,k);return;}
#define VEC(K) case K:vec<K>(x,y,data,sc,lut,m,n);break
 switch(k){VEC(2);VEC(3);VEC(4);VEC(5);VEC(6);VEC(8);VEC(16);VEC(17);}
}
#include "raw.h"
extern "C" void grouped(const float* x,float* y,const Job *jobs,int count,int m,int n){
 if(count!=8){original_group(x,y,jobs,count,m,n);return;}
 for(int i=0;i<count;i++)if(jobs[i].t!=1){original_group(x,y,jobs,count,m,n);return;}
 constexpr int grain=GRAIN;
 work::launch(count*m/grain,[&](int j){
  const Job& z=jobs[(j*grain)/m];int lo=(j*grain)%m;
  if(z.k==32)rawrows(x+z.first*n,y+z.first*m,z,n,lo,lo+grain);
  else runzen(z,x,y,m,n,lo,grain);
 });
}
// Leave the arithmetic tree unchanged. Complete the first six butterfly
// stages while each tile is in registers, before crossing cache lines.
static inline F butterfly(F a){
 F b=_mm512_permute_ps(a,0xb1);
 a=_mm512_mask_sub_ps(a+b,0xaaaa,b,a);
 b=_mm512_permute_ps(a,0x4e);a=_mm512_mask_sub_ps(a+b,0xcccc,b,a);
 b=_mm512_shuffle_f32x4(a,a,0xb1);a=_mm512_mask_sub_ps(a+b,0xf0f0,b,a);
 b=_mm512_shuffle_f32x4(a,a,0x4e);return _mm512_mask_sub_ps(a+b,0xff00,b,a);
}
extern "C" void fwht(float *x,int t,int n){
 const auto inv=_mm512_set1_ps(1.f/sqrtf(n));
 if(t>=64&&!work::active){
  work::launch((t+15)/16,[&](int r){fwht(x+r*16*n,std::min(16,t-r*16),n);});
  return;
 }
 for(int r=0;r<t;r++,x+=n){
  int grain=n%64?16:64;
  if(grain==16){
   for(int j=0;j<n;j+=16)_mm512_storeu_ps(x+j,butterfly(_mm512_loadu_ps(x+j)));
  }else for(int j=0;j<n;j+=64){
   F a=butterfly(_mm512_loadu_ps(x+j)),b=butterfly(_mm512_loadu_ps(x+j+16));
   F c=butterfly(_mm512_loadu_ps(x+j+32)),d=butterfly(_mm512_loadu_ps(x+j+48));
   F u=a+b,v=a-b,w=c+d,z=c-d;
   // Freeze the butterfly boundary even under the original -ffast-math flags.
   asm("" : "+v"(u),"+v"(v),"+v"(w),"+v"(z));
   _mm512_storeu_ps(x+j,u+w);_mm512_storeu_ps(x+j+16,v+z);
   _mm512_storeu_ps(x+j+32,u-w);_mm512_storeu_ps(x+j+48,v-z);
  }
  for(int h=grain;h<n;h*=2)for(int i=0;i<n;i+=h*2)for(int j=i;j<i+h;j+=16){
   F a=_mm512_loadu_ps(x+j), b=_mm512_loadu_ps(x+j+h);
   _mm512_storeu_ps(x+j,a+b);_mm512_storeu_ps(x+j+h,a-b);
  }
  for(int j=0;j<n;j+=16)_mm512_storeu_ps(x+j,_mm512_loadu_ps(x+j)*inv);
 }
}
extern "C" void ranges(int n,void(*f)(void*,int),void*ctx){
 work::launch(n,[&](int i){f(ctx,i);});
}
// Per-expert descriptors point directly into one of the memory mapped files.
// They carry only pointers and sizes. No cold float weights or route predictions.
struct Expert { const B* gu; const _Float16* gs; const float* gl; int64_t g;
 const B* dn; const _Float16* ds; const float* dl; int64_t d;
 const B* signs; int64_t off, length; };
extern "C" void hint(const Expert *tab, const int64_t *ids,int fd){
 for(int i=0;i<8;i++){
  auto &e=tab[ids[i]];
  if(e.length)posix_fadvise(fd,e.off,e.length,POSIX_FADV_WILLNEED);
 }
}
extern "C" int access8(const Expert *tab,const int64_t *ids,Job* jobs, float* signs,int populate){
 int count=0;
 for(int i=0;i<8;i++){
  auto &e=tab[ids[i]];
  jobs[i]={e.gu,e.gs,e.gl,e.g,i,1};
  jobs[8+i]={e.dn,e.ds,e.dl,e.d,i,1};
  if(e.length)count++;
 }
 std::atomic<int> bad{0};
 if(count && populate){
  work::launch(8,[&](int i){
   auto &e=tab[ids[i]];
   if(e.length && (populate&(1<<i)) && madvise((void*)e.gu,e.length,MADV_POPULATE_READ)) bad++;
  });
 }
 if(bad)return bad;
 for(int i=0;i<8;i++){
  auto &e=tab[ids[i]];
  for(int j=0;j<512;j+=16){
   F a;
   if(e.length){
    uint16_t bits;memcpy(&bits,e.signs+(j>>3),2);
    a=_mm512_mask_blend_ps(bits,_mm512_set1_ps(-1),_mm512_set1_ps(1));
   }else a=_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(e.signs+j))));
   _mm512_storeu_ps(signs+512*i+j,a);
  }
 }
 return 0;
}


// Reproduce the FP32 reduction and FMA order of the reference GDN path.
static inline float dot8(const F *s,const float *x){
 F a=s[1]*_mm512_loadu_ps(x+16);
 asm("" : "+v"(a));
 a=_mm512_fmadd_ps(s[0],_mm512_loadu_ps(x),a);
 for(int l=2;l<8;l++)a=_mm512_fmadd_ps(s[l],_mm512_loadu_ps(x+16*l),a);
 return _mm512_reduce_add_ps(a);
}
extern "C" void delta(float *state,const float *q,const float *k,const float *v,const float *beta,const float *g,float* out,int T){
 if(!work::active||T!=1){original_delta(state,q,k,v,beta,g,out,T);return;}
 work::launch(32,[&](int h){
  const float* Q=q+h/2*128; const float*K=k+h/2*128;
  for(int i=0;i<128;i++){
   float *d=state+h*16384+i*128;
   F a[8];
   for(int l=0;l<8;l++)a[l]=_mm512_loadu_ps(d+l*16)*_mm512_set1_ps(g[h]);
   float pred=dot8(a,K);
   float dv=(v[128*h+i]-pred)*beta[h];
   for(int l=0;l<8;l++){
    a[l]=_mm512_fmadd_ps(_mm512_loadu_ps(K+l*16),_mm512_set1_ps(dv),a[l]);
    _mm512_storeu_ps(d+l*16,a[l]);
   }
   out[h*128+i]=dot8(a,Q);
  }
 });
}
extern "C" void proj(const float *x,float* y,const B* code,const _Float16* sc,const float* lut,const int8_t* signs,int m,int n,int k){
 alignas(64) float u[8192];
 for(int i=0;i<n;i+=16){
  I a=_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(signs+i)));
  _mm512_store_ps(u+i,_mm512_loadu_ps(x+i)*_mm512_cvtepi32_ps(a));
 }
 fwht(u,1,n);
 mm(u,y,code,sc,lut,1,m,n,k);
}
// One lookup for the 16 PLE heads. Read exactly the rows selected by the model.
struct Bucket {int64_t fmt,stride,base; const float* lut;const int8_t* signs;};
extern "C" int ple_batch(int tokens,int fd,const int64_t* indices,const B* ids,const uint32_t* prefix,const Bucket* meta,int nb,float *out){
 std::atomic<int> failed{0};
 work::launch(tokens*16,[&](int i){
  const auto r=indices[i],begin=r&~int64_t(4095);
  int b=ids[r];auto &p=meta[b];
  int ordinal=prefix[(r>>12)*nb+b];
  for(int64_t j=begin;j<r;j++)ordinal+=ids[j]==b;
  B data[132]={};
  auto sz=p.stride;
  if(pread(fd,data,sz,p.base+ordinal*sz)!=sz){failed++;return;}
  _Float16 scale;
  memcpy(&scale,data+sz-2,2);data[sz-2]=data[sz-1]=0;
  int k=abs(p.fmt);bool tr=p.fmt<0;
  float* dst=out+i*128;
  for(int j=0;j<128;j++){
   int off=k*(tr?127-j:j);
   uint32_t z;memcpy(&z,data+off/8,4);
   int index=(z>>(off&7))&(tr?4095:(1<<k)-1);
   dst[j]=p.lut[index]*float(scale);
  }
  fwht(dst,1,128);
  for(int j=0;j<128;j++)dst[j]*=p.signs[j];
 });
 return failed.load();
}
#pragma GCC push_options
#pragma GCC optimize ("no-fast-math","fp-contract=off")
extern "C" void conv1(float* buf,const float* x,const float* w,float* out,int n,int dil){
 for(int j=0;j<n;++j){
  float z=buf[j]*w[4*j];
  z+=buf[n*dil+j]*w[4*j+1]; z+=buf[2*n*dil+j]*w[4*j+2];z+=x[j]*w[4*j+3];
  out[j]=z;
 }
 memmove(buf,buf+n,sizeof(float)*n*(3*dil-1));
 memcpy(buf+n*(3*dil-1),x,n*sizeof(float));
}
#pragma GCC pop_options
#include "batch.h"
#include "gdn.h"
