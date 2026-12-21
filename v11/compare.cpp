// Compare full-vocabulary logits for greedy predictions only while prefixes agree.
#include <iostream>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstring>
using namespace std;
int main(int argc,char** argv)try{
 if(argc!=3)throw runtime_error("compare fp32.bin int8.bin");
 ifstream f(argv[1],ios::binary|ios::ate),g(argv[2],ios::binary|ios::ate);
 constexpr int n=248320, stride=n*4;
 if(!f||!g||f.tellg()<=0||g.tellg()<=0||f.tellg()%stride||g.tellg()%stride)throw runtime_error("invalid logit file");
 int l=f.tellg()/stride,r=g.tellg()/stride;f.seekg(0);g.seekg(0);
 vector<float> a(n),b(n);
 int k=0,match=0; long long same=0;double mae=0,maxerr=0,kl=0;
 cout<<setprecision(10)<<"fp_rows="<<l<<" int8_rows="<<r<<'\n';
 while(k<min(l,r)){
  if(!f.read((char*)a.data(),stride)||!g.read((char*)b.data(),stride))throw runtime_error("short read");
  int i=max_element(a.begin(),a.end())-a.begin(),j=max_element(b.begin(),b.end())-b.begin();
  double p=0,q=0,d=0;
  for(int z=0;z<n;z++){
   if(!isfinite(a[z])||!isfinite(b[z]))throw runtime_error("nonfinite logit");
   double x=double(a[z])-a[i],y=double(b[z])-b[j],e=abs(double(a[z])-b[z]),w=exp(x);
   p+=w;q+=exp(y);d+=w*(x-y);mae+=e;maxerr=max(maxerr,e);
   same+=!memcmp(a.data()+z,b.data()+z,4);
  }
  ++k;kl+=d/p+log(q/p);
  if(i!=j){
   cout<<"first_mismatch_1_based="<<k<<" fp_id="<<i<<" int8_id="<<j<<" fp_gap="<<a[i]-a[j]<<" int8_gap="<<b[j]-b[i]<<"\n";
   break;
  }
  ++match;
 }
 cout<<"common_context_rows="<<k<<" greedy_top1_matches="<<match<<" bitwise_equal_logits="<<same<<"/"<<k*n
     <<" mae="<<mae/(k*n)<<" max_abs="<<maxerr<<" mean_KL_fp_to_int8_nats="<<kl/k<<"\n";
 return 0;
}catch(const exception&e){cerr<<e.what()<<endl;return 1;}
