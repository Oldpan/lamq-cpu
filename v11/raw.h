// One projection contains 2^21 weights and one contains 2^20.
template<int K> static void unpack_expert(const Job& z,int m,int n,float* dst){
 Packed<K> f;f.init(z.lut);
 work::launch(m/32,[&](int part){
  for(int i=part*32;i<(part+1)*32;i++){
   auto p=z.code+i*n*K/8;
   for(int j=0;j<n;j+=64){
    F w0,w1,w2,w3;f.get(p,j,n,w0,w1,w2,w3);auto out=dst+i*n+j;
    _mm512_store_ps(out,w0);_mm512_store_ps(out+16,w1);_mm512_store_ps(out+32,w2);_mm512_store_ps(out+48,w3);
   }
  }
 });
}
extern "C" void materialize(const Job*gu,const Job*dn,float*dst){
 auto fill=[](const Job& z,int m,int n,float*out){
  switch(z.k){
   case 2:unpack_expert<2>(z,m,n,out);break;
   case 3:unpack_expert<3>(z,m,n,out);break;
   case 4:unpack_expert<4>(z,m,n,out);break;
   default:std::abort();
  }
 };
 fill(*gu,1024,2048,dst);fill(*dn,2048,512,dst+(1<<21));
}
static void rawrows(const float*x,float*y,const Job& z,int n,int lo,int hi){
 for(int i=lo;i<hi;i++){
  const float*p=(const float*)z.code+i*n;
  F a=_mm512_setzero_ps(),b=a,c=a,d=a;
  for(int j=0;j<n;j+=64){
   a=_mm512_fmadd_ps(_mm512_load_ps(p+j),_mm512_loadu_ps(x+j),a);
   b=_mm512_fmadd_ps(_mm512_load_ps(p+j+16),_mm512_loadu_ps(x+j+16),b);
   c=_mm512_fmadd_ps(_mm512_load_ps(p+j+32),_mm512_loadu_ps(x+j+32),c);
   d=_mm512_fmadd_ps(_mm512_load_ps(p+j+48),_mm512_loadu_ps(x+j+48),d);
  }
  F first=a+d,second=b+c;
  asm("" : "+v"(first),"+v"(second));
  y[i]=_mm512_reduce_add_ps(first+second)*float(z.sc[i]);
 }
}
