// Extract 64 codes in parallel. Each 64-byte table holds one byte from
// every FP32 value. Reassemble bytes without an intermediate fp16 conversion.
template<int K> struct Plane {
 I table[4], blocks, shift, perm;
 void init(const float* lut){
  alignas(64) B bytes[4][64],shuffle[64],offset[64],amount[64];
  for(int i=0;i<64;i++){
   for(int j=0;j<4;j++)bytes[j][i]=((const B*)lut)[4*(i&((1<<K)-1))+j];
   shuffle[i]=(i%4)+(i%16)/4*16+(i/16)*4;
   offset[i]=(i/8)*K+(i%8);
   amount[i]=(i%8)*K;
  }
  blocks=_mm512_load_si512(offset);shift=_mm512_load_si512(amount);
  perm=_mm512_load_si512(shuffle);
  for(int j=0;j<4;j++)table[j]=_mm512_load_si512(bytes[j]);
 }
 inline void get(const B* p,F& w0,F& w1,F& w2,F& w3)const{
  I raw=_mm512_maskz_loadu_epi8((1ULL<<(K*8))-1,p);
  auto codes=_mm512_multishift_epi64_epi8(shift,_mm512_permutexvar_epi8(blocks,raw));
  I idx=_mm512_permutexvar_epi8(perm,codes);
  I a=_mm512_permutexvar_epi8(idx,table[0]),b=_mm512_permutexvar_epi8(idx,table[1]);
  I c=_mm512_permutexvar_epi8(idx,table[2]),d=_mm512_permutexvar_epi8(idx,table[3]);
  I l0=_mm512_unpacklo_epi8(a,b),l1=_mm512_unpackhi_epi8(a,b),h0=_mm512_unpacklo_epi8(c,d),h1=_mm512_unpackhi_epi8(c,d);
  w0=_mm512_castsi512_ps(_mm512_unpacklo_epi16(l0,h0));
  w1=_mm512_castsi512_ps(_mm512_unpackhi_epi16(l0,h0));
  w2=_mm512_castsi512_ps(_mm512_unpacklo_epi16(l1,h1));
  w3=_mm512_castsi512_ps(_mm512_unpackhi_epi16(l1,h1));
 }
};

// LM5 fits in two vector registers. The high bits from multishift
// are ignored by VPERMI2PS, whose 5-bit index is the packed symbol.
template<> struct Plane<5>{
 F low,high;I block,shift;
 void init(const float* lut){
  low=_mm512_loadu_ps(lut);high=_mm512_loadu_ps(lut+16);
  alignas(64) B off[64],amt[64];
  for(int i=0;i<64;i++){off[i]=i/8*5+i%8;amt[i]=i%8*5;}
  block=_mm512_load_si512(off);shift=_mm512_load_si512(amt);
 }
 inline void get(const B*p,F& a,F& b,F& c,F& d)const{
  I z=_mm512_multishift_epi64_epi8(shift,_mm512_permutexvar_epi8(block,_mm512_maskz_loadu_epi8((1ULL<<40)-1,p)));
  a=_mm512_permutex2var_ps(low,_mm512_cvtepu8_epi32(_mm512_castsi512_si128(z)),high);
  b=_mm512_permutex2var_ps(low,_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(z,1)),high);
  c=_mm512_permutex2var_ps(low,_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(z,2)),high);
  d=_mm512_permutex2var_ps(low,_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(z,3)),high);
 }
};
