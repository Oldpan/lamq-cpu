// A verification tile shares the unpacked weights, not the partial sums.
// Use the same four accumulators and reduction tree as the single-step kernel.
template<int K,int T>
static inline void tile(const Packed<K>& f,const float* x,float*y,const B* codes,
                       const _Float16* scales,int m,int n,int lo,int hi){
 const int stride=(K==17?16:K)*n/8;
 for(int i=lo;i<hi;i++){
  F a[T]={},b[T]={},c[T]={},d[T]={};
  auto p=codes+i*stride;
  for(int j=0;j<n;j+=64){
   F w0,w1,w2,w3;f.get(p,j,n,w0,w1,w2,w3);
   #pragma GCC unroll 4
   for(int r=0;r<T;r++){
    const float* z=x+n*r+j;
    a[r]=_mm512_fmadd_ps(w0,_mm512_loadu_ps(z),a[r]);
    b[r]=_mm512_fmadd_ps(w1,_mm512_loadu_ps(z+16),b[r]);
    c[r]=_mm512_fmadd_ps(w2,_mm512_loadu_ps(z+32),c[r]);
    d[r]=_mm512_fmadd_ps(w3,_mm512_loadu_ps(z+48),d[r]);
   }
  }
  #pragma GCC unroll 4
  for(int r=0;r<T;r++){
   F first,second;
   if constexpr(K<5){first=a[r]+d[r];second=b[r]+c[r];}
   else{first=a[r]+b[r];second=c[r]+d[r];}
   asm("" : "+v"(first),"+v"(second));
   y[m*r+i]=_mm512_reduce_add_ps(first+second)*(scales?float(scales[i]):1.f);
  }
 }
}
template<int K> static void multirows(const Packed<K>& f,const float*x,float*y,const B*code,const _Float16*sc,int t,int m,int n,int lo,int hi){
 switch(t){
  case 1:rows(f,x,y,code,sc,n,lo,hi);return;
  case 2:tile<K,2>(f,x,y,code,sc,m,n,lo,hi);return;
  case 3:tile<K,3>(f,x,y,code,sc,m,n,lo,hi);return;
  case 4:tile<K,4>(f,x,y,code,sc,m,n,lo,hi);return;
  default:std::abort();
 }
}
template<int K> static void runbatch(const float*x,float*y,const B*code,const _Float16*sc,
                                  const float* lut,int t,int m,int n){
 Packed<K> f;f.init(lut);
 int grain=std::max(8,(((m+31)/32)+7)&~7);
#ifdef LAMQ_V16
 if(m>=2048)grain=std::max(8,(((m+79)/80)+7)&~7);
#endif
 work::launch((m+grain-1)/grain,[&](int i){
  multirows<K>(f,x,y,code,sc,t,m,n,i*grain,std::min((i+1)*grain,m));
 });
}
extern "C" void batchmm(const float*x,float*y,const B*code,const _Float16*sc,const float*lut,int t,int m,int n,int k){
 #define SET(K) case K:runbatch<K>(x,y,code,sc,lut,t,m,n);break
 switch(k){SET(5);SET(6);SET(8);SET(16);SET(17);default:std::abort();}
 #undef SET
}
// Dispatch on projection shape, actual routed width and shared positions.
// Short single-position jobs stay on the assembly path. For selected tiles
// the scalar pair loads and vector FMA loop avoid gather queue pressure.
static bool hybrid=[](){const char*p=std::getenv("HYBRID");return !p||*p!='0';}();
static bool flex=[](){const char*p=std::getenv("FLEX");return !p||*p!='0';}();
template<int G> static void experts_impl(const float* x,float*y,const Job* jobs,int count,int m,int n){
 int order[32],len=0;
 for(int k:{2,3,4})for(int i=0;i<count;i++)if(jobs[i].k==k)order[len++]=i;
 assert(len==count);
#ifdef LAMQ_V16
 // Assign wide and expensive groups first so the last core does not
 // finish an entire high-cost tile while all other workers are waiting.
 if(host16::zen)std::sort(order,order+len,[&](int a,int b){
  return jobs[a].k+jobs[a].t > jobs[b].k+jobs[b].t;
 });
#endif
 work::launch(count*m/G,[&](int j){
  const Job& z=jobs[order[j*G/m]];int lo=(j*G)%m;
#ifdef LAMQ_V16
  if(host16::zen&&n==512&&z.k==2&&!host16::pairs){
   Packed<2> f;
   multirows<2>(f,x+z.first*n,y+z.first*m,z.code,z.sc,z.t,m,n,lo,lo+G);
   return;
  }
#endif
#ifdef LAMQ_V14
  if(lut_route::direct_lut(z,n)){
   lut_route::run(z,x,y,m,n,lo,G,false);
   return;
  }
#endif
  if(hybrid && n==512 && z.k==3 && z.t>=2){
   Packed<3> f;
   multirows<3>(f,x+z.first*n,y+z.first*m,z.code,z.sc,z.t,m,n,lo,lo+G);
  }else if(hybrid && n==2048 && z.k==4 && z.t>=3){
   Packed<4> f;
   multirows<4>(f,x+z.first*n,y+z.first*m,z.code,z.sc,z.t,m,n,lo,lo+G);
  }else runzen(z,x,y,m,n,lo,G);
 });
}
extern "C" void batchgroup(const float* x,float*y,const Job* jobs,int count,int m,int n){
#ifdef LAMQ_V16
 if(host16::zen&&flex){
  if(m==1024&&count<=6)experts_impl<32>(x,y,jobs,count,m,n);
  else experts_impl<64>(x,y,jobs,count,m,n);
  return;
 }
#endif
 if(flex && m==1024 && count<5)experts_impl<32>(x,y,jobs,count,m,n);
 else if(flex && m==2048 && count>=10)experts_impl<128>(x,y,jobs,count,m,n);
 else experts_impl<64>(x,y,jobs,count,m,n);
}
extern "C" int populate_jobs(const int64_t*req,int count){
 if(!count)return 0;
 std::atomic<int> failed{0};
 work::launch(count,[&](int i){
  if(madvise((void*)req[3*i+2],req[3*i+1],MADV_POPULATE_READ)!=0)failed++;
 });
 return failed.load();
}
