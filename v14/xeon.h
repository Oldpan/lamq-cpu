#pragma once
// Four FP32 weights per 18-bit index require a 4 MiB table. On Intel,
// use two weights per 14-bit index (128 KiB) with VBMI + VPGATHERDQ.
// All lookup values and the reduction order match the original kernel.
namespace xeon {
#define XEON_DECL(K) extern "C" { \
 ZenFn ix##K##x1,ix##K##x2,ix##K##x3,ix##K##x4; \
 ZenFn ip##K##x1,ip##K##x2,ip##K##x3,ip##K##x4,ip##K##x5,ip##K##x6,ip##K##x7,ip##K##x8,ip##K##x9,ip##K##x10; }
XEON_DECL(2)
XEON_DECL(3)
XEON_DECL(4)
#undef XEON_DECL
constexpr ZenFn *decode[][4]={
 {ix2x1,ix2x2,ix2x3,ix2x4},{ix3x1,ix3x2,ix3x3,ix3x4},{ix4x1,ix4x2,ix4x3,ix4x4}};
constexpr ZenFn *prompt[][10]={
 {ip2x1,ip2x2,ip2x3,ip2x4,ip2x5,ip2x6,ip2x7,ip2x8,ip2x9,ip2x10},
 {ip3x1,ip3x2,ip3x3,ip3x4,ip3x5,ip3x6,ip3x7,ip3x8,ip3x9,ip3x10},
 {ip4x1,ip4x2,ip4x3,ip4x4,ip4x5,ip4x6,ip4x7,ip4x8,ip4x9,ip4x10}};
static const int direct=[](){auto p=std::getenv("V14_DIRECT");return p?std::atoi(p):1;}();
inline bool direct_lut(const Job& z,int n){
 if(direct==1)return z.k==4||(z.k==3&&(n==2048||z.t==1));
 return z.k>=3 && (direct==z.k||direct==34);
}
static const bool pairs=[](){auto p=std::getenv("V14_PAIRS");return !p||*p!='0';}();
// Popular experts in prefill use a separate GEMM microkernel. Unpack
// 64 weights via the same 14-bit pair table. The first block must not
// read the following row, even when the next row is in mapped memory.
struct Panel {
 alignas(64) int offset[2][16]{};
 alignas(64) int shift[16]{};
 constexpr Panel(){
  for(int u=0;u<32;++u){
   int i=31-u;
   offset[u/16][u%16]=0x03020100+(i/2)*0x01010101;
   shift[u%16]=(i%2)*4;
  }
 }
};
static constexpr Panel panel{};
inline void unpack(const B* row,int j,int n,F& a,F& b,F& c,F& d){
 auto p=row+(n-j-64)/4;
 I raw=_mm512_maskz_loadu_epi8(j?0x3ffffu:0xffffu,p);
 auto decode=[&](int i,F& first,F& second){
  I idx=_mm512_permutexvar_epi8(_mm512_load_si512(panel.offset[i]),raw);
  idx=_mm512_srlv_epi32(idx,_mm512_load_si512(panel.shift))&_mm512_set1_epi32(16383);
  first=_mm512_castsi512_ps(_mm512_i32gather_epi64(_mm512_castsi512_si256(idx),pairtable<2>(),8));
  second=_mm512_castsi512_ps(_mm512_i32gather_epi64(_mm512_extracti64x4_epi64(idx,1),pairtable<2>(),8));
 };
 decode(0,a,b);decode(1,c,d);
}
inline void run(const Job& z,const float* x,float* y,int m,int n,int lo,int count,bool pp){
 assert(z.k>=2 && z.k<=4 && z.t>0 && z.t<=(pp?10:4));
 const void* lut=z.k==2?static_cast<const void*>(pairtable<2>()):static_cast<const void*>(z.lut);
 auto fn=pp?prompt[z.k-2][z.t-1]:decode[z.k-2][z.t-1];
 fn(z.code+(lo+1)*(n*z.k/8),x+z.first*n,y+z.first*m+lo,z.sc+lo,lut,count,n,m);
}
}
