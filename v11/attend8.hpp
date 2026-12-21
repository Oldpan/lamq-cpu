#pragma once
// Fused reads. Expand one vector into registers and consume it across
// query heads before loading the next. No expanded FP32 KV allocation.
template<int H> inline void attend8(const KV& kv,const float* query,float* out,int head,const Selection& pick){
 alignas(64) float scores[H][BUDGET+16];
 const int group=head/8;
 for(int j=0;j<pick.n;j++){
  auto& k=kv.k8[2*pick.tokens[j]+group];
  __m512 a[H]{},b[H]{},c[H]{},d[H]{};
  for(int t=0;t<256;t+=64){
   auto k0=k.read(t),k1=k.read(t+16),k2=k.read(t+32),k3=k.read(t+48);
   #pragma GCC unroll 4
   for(int h=0;h<H;h++){
    auto q=query+h*256+t;
    a[h]=_mm512_fmadd_ps(_mm512_loadu_ps(q),k0,a[h]);
    b[h]=_mm512_fmadd_ps(_mm512_loadu_ps(q+16),k1,b[h]);
    c[h]=_mm512_fmadd_ps(_mm512_loadu_ps(q+32),k2,c[h]);
    d[h]=_mm512_fmadd_ps(_mm512_loadu_ps(q+48),k3,d[h]);
   }
  }
  #pragma GCC unroll 4
  for(int h=0;h<H;h++)scores[h][j]=_mm512_reduce_add_ps((a[h]+b[h])+(c[h]+d[h]))*(1.f/16);
 }
 for(int h=0;h<H;h++)probabilities(scores[h],pick.n);
 for(int j=0;j<pick.n;j++){
  auto& v=kv.v8[2*pick.tokens[j]+group];
  __m512 p[H];
  #pragma GCC unroll 4
  for(int h=0;h<H;h++)p[h]=_mm512_set1_ps(scores[h][j]);
  for(int i=0;i<256;i+=16){
   auto val=v.read(i);
   #pragma GCC unroll 4
   for(int h=0;h<H;h++){
    auto y=out+h*256+i;
    _mm512_storeu_ps(y,_mm512_fmadd_ps(p[h],val,_mm512_loadu_ps(y)));
   }
  }
 }
}
