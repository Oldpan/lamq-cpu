#pragma once
// Signed, symmetric per-block KV. Each head has eight independent FP32
// scales. Q and the indexer remain FP32, as do scores, softmax and accumulators.
struct alignas(32) Head8 {
 int8_t code[256];
 float scale[8];
 inline void encode(const float *x){
  for(int j=0;j<8;j++){
   __m512 a=_mm512_loadu_ps(x+j*32),b=_mm512_loadu_ps(x+j*32+16);
   float mx=_mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a),_mm512_abs_ps(b)));
   float step=mx*(1.f/127.f);
   if(!(step>0))step=mx>0?mx:1.f;
   scale[j]=step;
   __m512 s=_mm512_set1_ps(step);
   auto qa=_mm512_cvtps_epi32(_mm512_div_ps(a,s));
   auto qb=_mm512_cvtps_epi32(_mm512_div_ps(b,s));
   _mm_store_si128((__m128i*)(code+j*32),_mm512_cvtsepi32_epi8(qa));
   _mm_store_si128((__m128i*)(code+j*32+16),_mm512_cvtsepi32_epi8(qb));
  }
 }
 inline __m512 read(int offset)const{
  const __m128i bytes=_mm_load_si128((const __m128i*)(code+offset));
  const auto x=_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes));
  return _mm512_mul_ps(x,_mm512_set1_ps(scale[offset/32]));
 }
};
static_assert(sizeof(Head8)==288);
inline bool int8_kv=false;
constexpr int kv_limit=65536;
inline size_t kv_row_bytes(bool quant){return quant?4*sizeof(Head8):4096;}
inline double cache_write_s=0;
