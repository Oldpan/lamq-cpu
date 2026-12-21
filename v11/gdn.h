// Multi-token GDN. Keep the 128-wide row in registers across speculative steps.
// Materialize the prefix snapshots in their final locations, without memcpy.
extern "C" void verify_gdn(float *state,float** checkpoints,const float *q,const float *k,const float *v,const float *beta,const float *g,float* out,int T){
 work::launch(32,[&](int h){
  for(int i=0;i<128;i++){
   int base=(h*128+i)*128;
   F a[8];
   for(int l=0;l<8;l++)a[l]=_mm512_loadu_ps(state+base+l*16);
   for(int t=0;t<T;t++){
    int z=t*32+h;const float *Q=q+(z/2)*128,*K=k+(z/2)*128;
    float* dst=(t==T-1?state:checkpoints[t])+base;
    for(int l=0;l<8;l++)a[l]=a[l]*_mm512_set1_ps(g[z]);
    float pred=dot8(a,K);
    float dv=(v[128*z+i]-pred)*beta[z];
    for(int l=0;l<8;l++){
     a[l]=_mm512_fmadd_ps(_mm512_loadu_ps(K+l*16),_mm512_set1_ps(dv),a[l]);
     _mm512_storeu_ps(dst+l*16,a[l]);
    }
    out[z*128+i]=dot8(a,Q);
   }
  }
 });
}
