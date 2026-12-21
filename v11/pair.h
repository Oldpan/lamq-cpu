// Packed pairs of consecutive trellis weights share 12-K bits of their code.
// A 12+K bit index retrieves both original floats, avoiding a second gather.
template<int K> struct Pairs {
 alignas(64) uint64_t tab[1<<(12+K)];
 void init(const float* lut){
  for(int i=0;i<(1<<(12+K));i++){
   float pair[]={lut[i>>K],lut[i&4095]};memcpy(tab+i,pair,8);
  }
 }
};
#if QUAD
alignas(2097152) static float quad[1<<18][4];
#endif
struct alignas(2097152) PairArena {Pairs<2> p2;Pairs<3> p3;Pairs<4> p4;};
static PairArena arena;
extern "C" void initialize(const float* a,const float* b,const float* c){
 madvise(&arena,sizeof(arena),MADV_HUGEPAGE);
 #if QUAD
 madvise(&quad,sizeof(quad),MADV_HUGEPAGE);
 for(int i=0;i<(1<<18);i++)for(int u=0;u<4;u++)quad[i][u]=a[(i>>(6-2*u))&4095];
#endif
 arena.p2.init(a);arena.p3.init(b);arena.p4.init(c);
}
template<int K> const uint64_t *pairtable(){
 if constexpr(K==2)return arena.p2.tab;
 if constexpr(K==3)return arena.p3.tab;
 return arena.p4.tab;
}
template<int K,int R> inline __m128i pack2(uint64_t src){
 constexpr int mask=(1<<(12+K))-1;
 auto t=pairtable<K>();int idx1=(src>>((14-R*4)*K))&mask;int idx2=(src>>((12-R*4)*K))&mask;
 __m128i a=_mm_loadl_epi64((const __m128i*)(t+idx1));
 return _mm_castpd_si128(_mm_loadh_pd(_mm_castsi128_pd(a),(const double*)(t+idx2)));
}
inline uint16_t u16(const B* p){uint16_t a;memcpy(&a,p,2);return a;}
inline uint32_t u32(const B* p){uint32_t a;memcpy(&a,p,4);return a;}

template<int K> inline __m128i twoindices(unsigned x,unsigned y){
 auto t=pairtable<K>();auto a=_mm_loadl_epi64((const __m128i*)(t+x));
 return _mm_castpd_si128(_mm_loadh_pd(_mm_castsi128_pd(a),(const double*)(t+y)));
}
template<int K> inline __m256i oct(const B* x){
 if constexpr(K==4){
  auto a=twoindices<K>(u16(x+3),u16(x+2));
  auto b=twoindices<K>(u16(x+1),u16(x));
  return _mm256_set_m128i(b,a);
 }else{
  unsigned a=u32(x+1),b=u32(x);
  auto hi=twoindices<K>((a>>10)&32767,(a>>4)&32767);
  auto lo=twoindices<K>((b>>6)&32767,b&32767);
  return _mm256_set_m128i(lo,hi);
 }
}
template<int K> inline F fourpair(const B* p,int extra){
#if DIRECT
 // Interior tiles have at least 16 more codes in this same row.
 // For the high edge, the fallthrough below explicitly zero-extends the row.
 if(extra){
  if constexpr(K==2){
   auto q=[](const B*x){return _mm_load_ps(quad[u32(x)&262143]);};
   __m256 a=_mm256_set_m128(q(p+2),q(p+3)),b=_mm256_set_m128(q(p),q(p+1));
   return _mm512_insertf32x8(_mm512_castps256_ps512(a),b,1);
  }else{
   __m256i a=oct<K>(p+K),b=oct<K>(p);
   return _mm512_castsi512_ps(_mm512_inserti64x4(_mm512_castsi256_si512(a),b,1));
  }
 }
#endif
 uint64_t src=0;
 if constexpr(K==2){uint32_t v;memcpy(&v,p,4);src=v;}
 if constexpr(K==3){uint32_t v;uint16_t hi;memcpy(&v,p,4);memcpy(&hi,p+4,2);src=uint64_t(v)|(uint64_t(hi)<<32);}
 if constexpr(K==4)memcpy(&src,p,8);
#if QUAD
 if constexpr(K==2){
  if(extra){uint16_t hi;memcpy(&hi,p+4,2);src|=uint64_t(hi)<<32;}
  __m256 a=_mm256_set_m128(_mm_load_ps(quad[(src>>16)&262143]),_mm_load_ps(quad[(src>>24)&262143]));
  __m256 b=_mm256_set_m128(_mm_load_ps(quad[src&262143]),_mm_load_ps(quad[(src>>8)&262143]));
  return _mm512_insertf32x8(_mm512_castps256_ps512(a),b,1);
 }
#endif
 if(extra){
  if constexpr(K==4){
   uint64_t tail;memcpy(&tail,p+2,8);
   __m256i a=_mm256_set_m128i(pack2<K,2>(tail),pack2<K,1>(tail));
   __m256i b=_mm256_set_m128i(pack2<K,3>(src),pack2<K,2>(src));
   return _mm512_castsi512_ps(_mm512_inserti64x4(_mm512_castsi256_si512(a),b,1));
  }else{
   uint16_t tail;memcpy(&tail,p+2*K,2);
   src|=uint64_t(tail)<<(16*K);
  }
 }
 __m256i a=_mm256_set_m128i(pack2<K,1>(src),pack2<K,0>(src));
 __m256i b=_mm256_set_m128i(pack2<K,3>(src),pack2<K,2>(src));
 return _mm512_castsi512_ps(_mm512_inserti64x4(_mm512_castsi256_si512(a),b,1));
}
