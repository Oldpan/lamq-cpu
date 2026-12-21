#pragma once
#include "base.hpp"
// Eight-way pairwise FP32 sum with fixed block boundaries for RMSNorm.
template<bool square>
inline float accumulate_row(const float*x,int n){
 if(n>128){int a=(n/2)&~7;return accumulate_row<square>(x,a)+accumulate_row<square>(x+a,n-a);}
 int i=0;float r=0;
 if(n>=8){
  __m256 sum=_mm256_setzero_ps();
  for(;i+8<=n;i+=8){
   __m256 a=_mm256_loadu_ps(x+i);sum=_mm256_add_ps(sum,square?_mm256_mul_ps(a,a):a);
  }
  alignas(32) float v[8];_mm256_store_ps(v,sum);
  r=((v[0]+v[1])+(v[2]+v[3]))+((v[4]+v[5])+(v[6]+v[7]));
 }
 for(;i<n;i++)r+=square?x[i]*x[i]:x[i];return r;
}
inline void unit_inplace(float*x,int n,bool mean=true){
 float den=sqrtf(accumulate_row<true>(x,n)/(mean?float(n):1.f)+1e-6f);
 for(int j=0;j<n;j++)x[j]/=den;
}
void normalize(Vec&x,const float* w,int size){
 int d=min(size,2048);
 for(int r=0;r<int(x.size());r+=d){
  unit_inplace(x.data()+r,d);
  auto a=w+(r%size);for(int j=0;j<d;j++)x[r+j]*=1.f+a[j];
 }
}
inline float dot(const float* x,const float* w,int n){
 __m512 a=_mm512_setzero_ps(),b=a,c=a,d=a;
 for(int i=0;i<n;i+=64){
  a=_mm512_fmadd_ps(_mm512_loadu_ps(x+i),_mm512_loadu_ps(w+i),a);
  b=_mm512_fmadd_ps(_mm512_loadu_ps(x+i+16),_mm512_loadu_ps(w+i+16),b);
  c=_mm512_fmadd_ps(_mm512_loadu_ps(x+i+32),_mm512_loadu_ps(w+i+32),c);
  d=_mm512_fmadd_ps(_mm512_loadu_ps(x+i+48),_mm512_loadu_ps(w+i+48),d);
 }
 return _mm512_reduce_add_ps((a+b)+(c+d));
}
extern "C" __m512 _ZGVeN16v_expf(__m512);
inline void activate(Vec&v,bool silu,float factor=1.f){
 int n=v.size(),i=0;
 const auto one=_mm512_set1_ps(1.f);
 // Four verification positions must use scalar expf for four-lane gates, just like four single steps.
 for(;i+16<=n&&!(verifying&&n==16);i+=16){
  auto x=_mm512_loadu_ps(v.data()+i)*_mm512_set1_ps(factor);
  auto y=one/(one+_ZGVeN16v_expf(_mm512_min_ps(-x,_mm512_set1_ps(88.f))));
  _mm512_storeu_ps(v.data()+i,silu?x*y:y);
 }
 for(;i<n;i++){float x=v[i]*factor;float y=1.f/(1.f+expf(min(-x,88.f)));v[i]=silu?x*y:y;}
}
void probabilities(float*x,int n){
 float m=*max_element(x,x+n);
 for(int i=0;i<n;i++)x[i]=expf(x[i]-m);
 float d=accumulate_row<false>(x,n);for(int i=0;i<n;i++)x[i]/=d;
}
inline void add_vec(Vec&a,const Vec&b){for(size_t j=0;j<a.size();j++)a[j]+=b[j];}
inline void times(Vec&a,const Vec&b){for(size_t j=0;j<a.size();j++)a[j]*=b[j];}
Vec values(const Tensor&t){
 if(t.dtype=="F32")return Vec(t.as<float>(),t.as<float>()+t.bytes/4);
 check(t.dtype=="BF16"||t.dtype=="F16","unexpected dtype "+t.dtype);Vec r(t.bytes/2);
 for(size_t i=0;i<r.size();i++)r[i]=t.dtype=="F16"?float(t.as<Half>()[i]):bf16(t.as<uint16_t>()[i]);return r;
}
void mix(Vec&x,const Vec&y,const Vec&gate){
 for(int i=0;i<int(gate.size());i++)for(int j=0;j<2048;j++)x[2048*i+j]+=gate[i]*y[2048*(i/4)+j];
}
Vec blend(const Vec&z,const Vec&a){
 Vec y(z.size()/4);
 for(int r=0;r<int(y.size());r+=2048)for(int i=0;i<2048;i++){
  int j=r*4+i;
  float v=a[j]*z[j];for(int k=1;k<4;k++)v+=a[j+2048*k]*z[j+2048*k];y[r+i]=v*.25f;
 }
 return y;
}
struct PLE {
 Store signs;Mapping idx,file;vector<Bucket> buckets;
 int prev1=248044,prev2=248044;const i64 *mult,*sizes,*offsets;int count;
 void load(Store& tab,Store& steer){
  Object meta(root+"ple_ngram_meta.json");count=meta["num_rows"].val();
  signs.read(hot+"ple_ngram_meta.safetensors");idx.openfile(root+"ple_ngram_index.bin");file.openfile(root+"ple_ngram.bin",false,false);
  string p="model.language_model.layers.1.ple.ple_embedding.";
  mult=steer[p+"layer_multipliers"].as<i64>();sizes=steer[p+"ngram_heads_vocab_sizes"].as<i64>();offsets=steer[p+"ngram_heads_offsets"].as<i64>();
  auto a=meta["buckets"];for(int i=0;i<a.size();i++){
   auto b=a.at(i);string fmt=b["fmt"].str();int k=fmt.back()-'0';
   check(b["row_bytes"].val()==k*16+2&&k>=2&&k<=6,"PLE width");
   buckets.push_back({fmt[0]=='r'?-k:k,b["row_bytes"].val(),b["byte_offset"].val(),tab[fmt].as<float>(),signs["b"+to_string(i)+".s_in"].as<int8_t>()});
  }
 }
 Vec lookup(const IDs&ids){
  Vec out(ids.size()*2048);int t=0;vector<i64> indices(ids.size()*16);
  for(int tok:ids){
   i64 a=tok*mult[0]^(prev1*mult[1]),b=a^(prev2*mult[2]);i64 *rows=indices.data()+16*t;
   for(int i=0;i<16;i++){rows[i]=(i<8?a:b)%sizes[i]+offsets[i];check(rows[i]>=0&&rows[i]<count,"PLE row");}
   prev2=tok==248044?248044:prev1;prev1=tok;
   t++;
  }
  if(ple_batch(t,file.fd,indices.data(),idx.p,(const uint32_t*)(idx.p+count),buckets.data(),buckets.size(),out.data()))throw runtime_error("PLE read");
  return out;
 }
};
