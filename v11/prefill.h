#pragma once
// Preserve the two independent v8 FP32 chains per output. Load a small
// panel of decoded rows once and reuse across all tokens in the job.
template<int M,int T>
__attribute__((noinline)) static void pp_panel(const float* __restrict w,const float* __restrict x,
 float* __restrict y,const _Float16* sc,int n,int m){
 F sum[2][M][T];
 #pragma GCC unroll 2
 for(int h=0;h<2;h++)
  #pragma GCC unroll 4
  for(int d=0;d<M;d++)
   #pragma GCC unroll 6
   for(int r=0;r<T;r++)sum[h][d][r]=_mm512_setzero_ps();
 for(int j=0;j<n;j+=32){
  #pragma GCC unroll 2
  for(int h=0;h<2;h++){
   F wt[M];
   #pragma GCC unroll 4
   for(int d=0;d<M;d++)wt[d]=_mm512_load_ps(w+d*n+j+h*16);
   #pragma GCC unroll 6
   for(int r=0;r<T;r++){
    F xv=_mm512_loadu_ps(x+r*n+j+h*16);
    #pragma GCC unroll 4
    for(int d=0;d<M;d++)sum[h][d][r]=_mm512_fmadd_ps(wt[d],xv,sum[h][d][r]);
   }
  }
 }
 #pragma GCC unroll 4
 for(int d=0;d<M;d++){
  float scale=sc?float(sc[d]):1.f;
  #pragma GCC unroll 6
  for(int r=0;r<T;r++)y[r*m+d]=_mm512_reduce_add_ps(sum[0][d][r]+sum[1][d][r])*scale;
 }
}
// The activated input can exceed a core's private L2. Expand one
// bounded block of output rows. Iterate a slab of tokens across that
// block before advancing to a new slab. Never expand a whole layer.
template<int M> static inline void pp_run(const float *w,const float *x,float *y,
 const _Float16 *s,int t,int m,int n){
 int r=0;
 for(;r+4<=t;r+=4)pp_panel<M,4>(w,x+r*n,y+r*m,s,n,m);
 switch(t-r){
  case 3:pp_panel<M,3>(w,x+r*n,y+r*m,s,n,m);break;
  case 2:pp_panel<M,2>(w,x+r*n,y+r*m,s,n,m);break;
  case 1:pp_panel<M,1>(w,x+r*n,y+r*m,s,n,m);break;
 }
}
template<int K> static void pp_dense(const float *x,float *y,const B *data,const _Float16* sc,const float *lut,int t,int m,int n){
 Packed<K> f;f.init(lut);
 int stride=(K==17?16:K)*n/8;
 constexpr int cap=73728;
 int rows=std::min(36,cap/(3*n)*3),step=std::min(32,81920/(4*n)*4);
 #pragma omp parallel
 {
  alignas(64) float w[cap];
  #pragma omp for schedule(dynamic,1)
  for(int i=0;i<m;i+=rows){
   int cnt=std::min(rows,m-i);
   for(int d=0;d<cnt;d++){
    auto p=data+size_t(i+d)*stride;
    for(int j=0;j<n;j+=64){
     F a,b,c,e;f.get(p,j,n,a,b,c,e);
     float* v=w+n*d+j;
     _mm512_store_ps(v,a);_mm512_store_ps(v+16,b);_mm512_store_ps(v+32,c);_mm512_store_ps(v+48,e);
    }
   }
   for(int k=0;k<t;k+=step){
    int len=std::min(t-k,step);
    int d=0;
    for(;d+3<=cnt;d+=3)pp_run<3>(w+n*d,x+k*n,y+k*m+i+d,sc?sc+i+d:nullptr,len,m,n);
    for(;d<cnt;d++)pp_run<1>(w+n*d,x+k*n,y+k*m+i+d,sc?sc+i+d:nullptr,len,m,n);
   }
  }
 }
}
static void pp_mat(const float *x,float *y,const B *data,const _Float16 *sc,const float* lut,int t,int m,int n,int k){
 if(n%64==0 && n<=8192){
  #define PP_CASE(K) case K:pp_dense<K>(x,y,data,sc,lut,t,m,n);return
  switch(k){PP_CASE(5);PP_CASE(6);PP_CASE(8);PP_CASE(16);PP_CASE(17);}
  #undef PP_CASE
 }
 original_mat(x,y,data,sc,lut,t,m,n,k);
}

#define PP_DECL(K) extern "C" {ZenFn pp##K##x1,pp##K##x2,pp##K##x3,pp##K##x4,pp##K##x5,pp##K##x6,pp##K##x7,pp##K##x8,pp##K##x9,pp##K##x10;}
PP_DECL(2)
PP_DECL(3)
PP_DECL(4)
#undef PP_DECL
constexpr ZenFn* ppkern[3][10]={
 {pp2x1,pp2x2,pp2x3,pp2x4,pp2x5,pp2x6,pp2x7,pp2x8,pp2x9,pp2x10},
 {pp3x1,pp3x2,pp3x3,pp3x4,pp3x5,pp3x6,pp3x7,pp3x8,pp3x9,pp3x10},
 {pp4x1,pp4x2,pp4x3,pp4x4,pp4x5,pp4x6,pp4x7,pp4x8,pp4x9,pp4x10}
};
// For a popular expert, repeated unpack passes cost more than keeping
// three rows of FP32 weights on the worker stack. Use the same microkernel
// as dense projections and never share reductions between positions.
template<int K> static void pp_many(const Job& z,const float* x,float* y,int m,int n,int lo,int hi){
 Packed<K> f;
 alignas(64) float w[3*2048];
 for(int i=lo;i<hi;i+=3){
  int cnt=std::min(3,hi-i);
  for(int d=0;d<cnt;d++){
   const B *p=z.code+(i+d)*(n*K/8);
   for(int j=0;j<n;j+=64){
    F a,b,c,e;
#ifdef LAMQ_V14
    if(K==2&&lut_route::pairs)lut_route::unpack(p,j,n,a,b,c,e);
    else
#endif
    f.get(p,j,n,a,b,c,e);
    float* v=w+d*n+j;
    _mm512_store_ps(v,a);_mm512_store_ps(v+16,b);_mm512_store_ps(v+32,c);_mm512_store_ps(v+48,e);
   }
  }
  if(cnt==3)pp_run<3>(w,x,y+i,z.sc+i,z.t,m,n);
  else for(int d=0;d<cnt;d++)pp_run<1>(w+d*n,x,y+i+d,z.sc+i+d,z.t,m,n);
 }
}
extern "C" void ppgroup(const float* x,float* y,const Job *jobs,int count,int m,int n){
 const void* tables[3]={quad,pairtable<3>(),pairtable<4>()};
 constexpr int grain=64;
 assert(count<=256&&m%grain==0&&n%64==0&&n<=2048);
 int order[256];
 for(int i=0;i<count;i++)order[i]=i;
 std::sort(order,order+count,[&](int i,int j){
  return jobs[i].t!=jobs[j].t?jobs[i].t>jobs[j].t:jobs[i].k<jobs[j].k;
 });
 work::launch(count*(m/grain),[&](int j){
  const Job& z=jobs[order[j/(m/grain)]];int lo=(j*grain)%m;
  if(z.t==1){runzen(z,x,y,m,n,lo,grain);return;}
#ifdef LAMQ_V14
  if(z.t<=10 && ((z.k==2 && lut_route::pairs)||lut_route::direct_lut(z,n))){
   lut_route::run(z,x,y,m,n,lo,grain,true);
   return;
  }
#endif
  if(z.t>10){
   const float* in=x+z.first*n;float* out=y+z.first*m;
   if(z.k==2)pp_many<2>(z,in,out,m,n,lo,lo+grain);
   else if(z.k==3)pp_many<3>(z,in,out,m,n,lo,lo+grain);
   else pp_many<4>(z,in,out,m,n,lo,lo+grain);
   return;
  }
  for(int r=0;r<z.t;r+=10){
   int nr=std::min<int>(z.t-r,10);
   ppkern[z.k-2][nr-1](z.code+(lo+1)*(n*z.k/8),x+(z.first+r)*n,y+(z.first+r)*m+lo,z.sc+lo,tables[z.k-2],grain,n,m);
  }
 });
}
