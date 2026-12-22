// Concurrent decode tiles on independent experts, fixed FP32 inputs.
// Link exactly the same assembly objects and C++ kernel flags as the worker.
#include "../v11/speed.cpp"
#include <random>
#include <chrono>
#include <iostream>
#include <vector>
#include <cstring>
int main(){
 using namespace std;
 mt19937 rng(16);
 vector<float> lut(4096);for(auto&v:lut)v=float(int(rng()%20001)-10000)*.0001f;
 initialize(lut.data(),lut.data(),lut.data());
 pool_start(8);
 cout<<"k,n,t,assembly_us,xeon_us,intrinsics_us\n";
 for(int k:{2,3,4})for(int n:{2048,512})for(int t:{1,2,3,4}){
  int m=n==2048?1024:2048;
  constexpr int count=8;
  vector<B> packed(count*m*n*k/8);for(auto&b:packed)b=rng();
  vector<_Float16> scales(m*count);for(auto&v:scales)v=_Float16(lut[rng()%4096]);
  vector<float>x(n*t*count),ref(m*t*count),out(m*t*count);for(auto&v:x)v=lut[rng()%4096];
  auto once=[&](int mode){
   work::launch(count*m/64,[&](int job){
    int i=job*64/m,lo=job*64%m;
    Job z{packed.data()+i*m*n*k/8,scales.data()+i*m,lut.data(),k,i*t,t};
    auto dst=mode?out.data():ref.data();
    const void* table[3]={quad,pairtable<3>(),pairtable<4>()};
    if(mode==0)kernels[k-2][t-1](z.code+(lo+1)*n*k/8,x.data()+i*t*n,dst+i*t*m+lo,z.sc+lo,table[k-2],64,n,m);
    else if(mode==1)xeon::run(z,x.data(),dst,m,n,lo,64,false);
    else{
     auto run=[&](auto bit){
      Packed<decltype(bit)::value> f;
      multirows(f,x.data()+i*t*n,dst+i*t*m,z.code,z.sc,t,m,n,lo,lo+64);
     };
     if(k==2)run(integral_constant<int,2>{});
     if(k==3)run(integral_constant<int,3>{});
     if(k==4)run(integral_constant<int,4>{});
    }
   });
  };
  vector<double> samples[3];
  for(int i=0;i<3;i++){
   once(i);if(i&&memcmp(ref.data(),out.data(),ref.size()*4)){cerr<<"FP32 mismatch "<<k<<" "<<n<<" "<<t<<" "<<i<<endl;return 1;}
  }
  for(int r=0;r<11;r++)for(int j=0;j<3;j++){
   int mode=(r+j)%3;auto begin=chrono::steady_clock::now();once(mode);
   samples[mode].push_back(chrono::duration<double,micro>(chrono::steady_clock::now()-begin).count());
  }
  cout<<k<<","<<n<<","<<t;
  for(auto&v:samples){sort(v.begin(),v.end());cout<<","<<v[5];}
  cout<<endl;
 }
 pool_stop();
}
