// CPU implementation for the Qwen4-35B-A3B 3.5+17.1 GB split. AVX-512 VBMI, F16C.
#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
using B=unsigned char;
using F=__m512;
using I=__m512i;
extern "C" void fwht(float *x,int t,int n){
    float inv=1.f/sqrtf(n);
    for(int i=0;i<t;++i,x+=n){
        for(int h=1;h<n;h*=2){
            for(int j=0;j<n;j+=2*h){
                #pragma omp simd
                for(int l=j;l<j+h;++l){
                    float a=x[l], b=x[l+h];x[l]=a+b;x[l+h]=a-b;
                }
            }
        }
        for(int j=0;j<n;++j)x[j]*=inv;
    }
}
// Sixteen lanes read short windows using one shuffled register. Trellis states
// run backwards across the stream. Mask the high end of each row independently.
template<int K> struct Format {
    static constexpr bool tr=K<5;
    static constexpr int bytes=K==17?32:K*2;
    I select,shift;F l0,l1,l2,l3; const float *table;
    explicit Format(const float *lut):table(lut) {
        alignas(64) B index[64]; alignas(64) int off[16];
        for(int j=0;j<16;++j){
            int b=K*(tr?15-j:j);off[j]=b%8;
            for(int u=0;u<4;++u)index[j*4+u]=b/8+u;
        }
        select=_mm512_load_si512(index);shift=_mm512_load_si512(off);
        if constexpr(K==5 || K==6){
            l0=_mm512_loadu_ps(lut);l1=_mm512_loadu_ps(lut+16);
            if constexpr(K==6){l2=_mm512_loadu_ps(lut+32);l3=_mm512_loadu_ps(lut+48);}
        }
    }
    inline F get(const B* row,int j,int n)const {
        if constexpr(K==16)return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(row+2*j)));
        if constexpr(K==17)return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(row+2*j))),16));
        if constexpr(K==8)return _mm512_i32gather_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(row+j))),table,4);
        const B *p=row+(tr?(n-j-16):j)*K/8;
        const int nb=K>=8?0:bytes+((tr && j!=0)?2:0);
        __m128i dat=_mm_maskz_loadu_epi8((1u<<nb)-1,p);
        I v=_mm512_permutexvar_epi8(select,_mm512_castsi128_si512(dat));
        I idx=_mm512_srlv_epi32(v,shift);
        if constexpr(tr)return _mm512_i32gather_ps(_mm512_and_si512(idx,_mm512_set1_epi32(4095)),table,4);
        F a=_mm512_permutex2var_ps(l0,idx,l1);
        if constexpr(K==5)return a;
        return _mm512_mask_blend_ps(_mm512_test_epi32_mask(idx,_mm512_set1_epi32(32)),a,_mm512_permutex2var_ps(l2,idx,l3));
    }
};
template<int K> void mat(const float* __restrict x,float* __restrict y,const B* data,const _Float16 *scale,const float* lut,int t,int m,int n,int lo=0,int hi=-1){
    Format<K> f(lut);
    int stride=(K==17?16:K)*n/8;
    bool group=hi>=0; if(!group)hi=m;
    #pragma omp parallel for schedule(static) if(!group)
    for(int i=lo;i<hi;i++){
        const B *p=data+i*stride;
        float sc=scale?float(scale[i]):1.f;
        if(t==1){
            F a=_mm512_setzero_ps(), b=a, c=a, d=a;
            for(int j=0;j<n;j+=64){
                a=_mm512_fmadd_ps(f.get(p,j,n),_mm512_loadu_ps(x+j),a);
                b=_mm512_fmadd_ps(f.get(p,j+16,n),_mm512_loadu_ps(x+j+16),b);
                c=_mm512_fmadd_ps(f.get(p,j+32,n),_mm512_loadu_ps(x+j+32),c);
                d=_mm512_fmadd_ps(f.get(p,j+48,n),_mm512_loadu_ps(x+j+48),d);
            }
            y[i]=_mm512_reduce_add_ps((a+b)+(c+d))*sc;
        }else{
            alignas(64) float w[8192];
            for(int j=0;j<n;j+=16)_mm512_store_ps(w+j,f.get(p,j,n));
            for(int r=0;r<t;r++){
                const float* xx=x+r*n;
                F a=_mm512_setzero_ps(), b=a;
                for(int j=0;j<n;j+=32){
                    a=_mm512_fmadd_ps(_mm512_load_ps(w+j),_mm512_loadu_ps(xx+j),a);
                    b=_mm512_fmadd_ps(_mm512_load_ps(w+j+16),_mm512_loadu_ps(xx+j+16),b);
                }
                y[r*m+i]=_mm512_reduce_add_ps(a+b)*sc;
            }
        }
    }
}
extern "C" void mm(const float* x,float* y,const B* data,const _Float16* sc,const float* lut,int t,int m,int n,int k){
#define CALL(K) case K:mat<K>(x,y,data,sc,lut,t,m,n);break
    switch(k){CALL(2);CALL(3);CALL(4);CALL(5);CALL(6);CALL(8);CALL(16);CALL(17);}
}
extern "C" void delta(float *state,const float *q,const float *k,const float *v,const float *beta,const float *g,float* out,int T){
    #pragma omp parallel for schedule(static)
    for(int h=0;h<32;h++){
        float *s=state+h*128*128;
        for(int t=0;t<T;t++){
            int z=t*32+h;const float* K=k+128*(z/2); const float* Q=q+128*(z/2);
            for(int i=0;i<128;i++){
                float *d=s+i*128;float a=0,b=0;
                #pragma omp simd reduction(+:a)
                for(int j=0;j<128;j++){d[j]*=g[z];a+=d[j]*K[j];}
                float dv=(v[128*z+i]-a)*beta[z];
                #pragma omp simd reduction(+:b)
                for(int j=0;j<128;j++){d[j]+=dv*K[j];b+=d[j]*Q[j];}
                out[128*z+i]=b;
            }
        }
    }
}
// Descriptor for one side of a routed expert. Each expert reads a contiguous
// run of prompt tokens, reusing each decoded row across that run.
struct Job { const B* code;const _Float16* sc;const float* lut;int64_t k,first,t;};
extern "C" void grouped(const float* X,float* Y,const Job *jobs,int count,int m,int n){
    constexpr int grain=128;
    #pragma omp parallel for schedule(dynamic,1)
    for(int r=0;r<count*m/grain;r++){
        const Job &p=jobs[(r*grain)/m];
        int lo=r*grain%m;
        const float* x=X+p.first*n;
        float* y=Y+p.first*m;
#define CASE(K) case K:mat<K>(x,y,p.code,p.sc,p.lut,p.t,m,n,lo,lo+grain); break
        switch(p.k){CASE(2);CASE(3);CASE(4);}
    }
}
