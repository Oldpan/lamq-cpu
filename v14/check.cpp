// Compare alternate 2/3/4-bit paths on full-size layer shapes with seeded inputs.
// Uses the same machine-code objects as the worker. No model files needed.
#include "../v11/base.hpp"
#include <random>
using Fn=void(const Byte*,const float*,float*,const Half*,const void*,long,long,long);
extern "C" {
Fn zen2x1,zen2x2,zen2x3,zen2x4;
Fn ix2x1,ix2x2,ix2x3,ix2x4;
Fn pp2x2,pp2x3,pp2x4,pp2x5,pp2x6,pp2x7,pp2x8,pp2x9,pp2x10;
Fn ip2x2,ip2x3,ip2x4,ip2x5,ip2x6,ip2x7,ip2x8,ip2x9,ip2x10;
Fn zen3x1,zen3x2,zen3x3,zen3x4;
Fn ix3x1,ix3x2,ix3x3,ix3x4;
Fn pp3x2,pp3x3,pp3x4,pp3x5,pp3x6,pp3x7,pp3x8,pp3x9,pp3x10;
Fn ip3x2,ip3x3,ip3x4,ip3x5,ip3x6,ip3x7,ip3x8,ip3x9,ip3x10;
Fn zen4x1,zen4x2,zen4x3,zen4x4;
Fn ix4x1,ix4x2,ix4x3,ix4x4;
Fn pp4x2,pp4x3,pp4x4,pp4x5,pp4x6,pp4x7,pp4x8,pp4x9,pp4x10;
Fn ip4x2,ip4x3,ip4x4,ip4x5,ip4x6,ip4x7,ip4x8,ip4x9,ip4x10;
}
int main(){
 Fn* old[][13]={
  {zen2x1,zen2x2,zen2x3,zen2x4,pp2x2,pp2x3,pp2x4,pp2x5,pp2x6,pp2x7,pp2x8,pp2x9,pp2x10},
  {zen3x1,zen3x2,zen3x3,zen3x4,pp3x2,pp3x3,pp3x4,pp3x5,pp3x6,pp3x7,pp3x8,pp3x9,pp3x10},
  {zen4x1,zen4x2,zen4x3,zen4x4,pp4x2,pp4x3,pp4x4,pp4x5,pp4x6,pp4x7,pp4x8,pp4x9,pp4x10}};
 Fn* alt[][13]={
  {ix2x1,ix2x2,ix2x3,ix2x4,ip2x2,ip2x3,ip2x4,ip2x5,ip2x6,ip2x7,ip2x8,ip2x9,ip2x10},
  {ix3x1,ix3x2,ix3x3,ix3x4,ip3x2,ip3x3,ip3x4,ip3x5,ip3x6,ip3x7,ip3x8,ip3x9,ip3x10},
  {ix4x1,ix4x2,ix4x3,ix4x4,ip4x2,ip4x3,ip4x4,ip4x5,ip4x6,ip4x7,ip4x8,ip4x9,ip4x10}};
 mt19937 g(14);
 auto value=[&](){return float(int(g()%20001)-10000)*.0001f;};
 Vec lut(4096),quad(4*262144),pair(2*65536);
 for(auto& f:lut)f=value();
 for(int i=0;i<262144;i++)for(int j=0;j<4;j++)quad[4*i+j]=lut[(i>>(6-2*j))&4095];
 cout<<"bits,phase,n,t,v13_us,xeon_us,speedup"<<endl;
 for(int k:{2,3,4})for(int n:{2048,512}){
  for(int i=0;i<(1<<(12+k));i++){pair[2*i]=lut[i>>k];pair[2*i+1]=lut[i&4095];}
  auto* ref=k==2?quad.data():pair.data();
  auto* test=k==2?pair.data():lut.data();
  int m=n==2048?1024:2048;
  vector<Byte> packed(m*n*k/8);for(auto& b:packed)b=g();
  vector<Half> sc(m);for(auto& f:sc)f=Half(value());
  Vec x(n*10);for(auto& f:x)f=value();
  for(int l=0;l<13;l++){
   int t=l<4?l+1:l-2;
   Vec o(t*m),y(t*m);
   auto once=[&](bool fast){
    (fast?alt[k-2][l]:old[k-2][l])(packed.data()+n*k/8,x.data(),(fast?y:o).data(),sc.data(),fast?test:ref,m,n,m);
   };
   once(false);once(true);
   check(!memcmp(o.data(),y.data(),m*t*4),"FP32 mismatch");
   vector<double> d[2];
   for(int i=0;i<14;i++){
    int j=(i+(i/2))&1;
    auto start=now();once(j);d[j].push_back((now()-start)*1e6);
   }
   for(auto& row:d)sort(row.begin(),row.end());
   cout<<k<<","<<(l<4?"decode":"prefill")<<","<<n<<","<<t<<","<<d[0][3]<<","<<d[1][3]<<","<<d[0][3]/d[1][3]<<endl;
  }
 }
}
