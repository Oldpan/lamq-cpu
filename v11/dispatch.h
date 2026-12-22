#pragma once
#include <cassert>
using ZenFn=void(const B*,const float*,float*,const _Float16*,const void*,long,long,long);
#define ZEN_DECL(K) extern "C" {ZenFn zen##K##x1,zen##K##x2,zen##K##x3,zen##K##x4;}
ZEN_DECL(2)
ZEN_DECL(3)
ZEN_DECL(4)
#undef ZEN_DECL
constexpr ZenFn* kernels[3][4]={
 {zen2x1,zen2x2,zen2x3,zen2x4},
 {zen3x1,zen3x2,zen3x3,zen3x4},
 {zen4x1,zen4x2,zen4x3,zen4x4}
};
#ifdef LAMQ_V14
#include "../v14/xeon.h"
#ifdef LAMQ_V16
#include "../v16/dispatch.h"
namespace lut_route=host16;
#else
namespace lut_route=xeon;
#endif
#endif
static inline void runzen(const Job& z,const float* x,float* y,int m,int n,int lo,int count){
 assert(z.k>=2 && z.k<=4 && z.t>=1 && z.t<=4 && z.sc && n>=64 && n%64==0 && count>0);
 const void* tables[3]={quad,pairtable<3>(),pairtable<4>()};
#ifdef LAMQ_V14
 if((z.k==2 && lut_route::pairs)||lut_route::direct_lut(z,n)){
  lut_route::run(z,x,y,m,n,lo,count,false);
  return;
 }
#endif
 auto fn=kernels[z.k-2][z.t-1];
 fn(z.code+(lo+1)*(n*z.k/8),x+z.first*n,y+z.first*m+lo,z.sc+lo,tables[z.k-2],count,n,m);
}
