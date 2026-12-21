// Native static-image ViT for the LAMQ 2.5 bpw Qwen4 split bundle.
// One unpacked matrix at a time. Input is tightly packed RGB, not planar.
#include "../v11/base.hpp"
#include <iostream>
using B=uint16_t;
using BF=vector<B,CacheAligned<B>>;
extern "C" int dnnl_gemm_bf16bf16f32(char,char,int64_t,int64_t,int64_t,float,const B*,int64_t,const B*,int64_t,float,float*,int64_t);
inline B pack(float v){uint32_t a;memcpy(&a,&v,4);return B((a+0x7fff+((a>>16)&1))>>16);}
inline float r16(float x){return bf16(pack(x));}
constexpr int C=1152,F=4304,H=16,D=72;
struct Tower{
 Store weights,tables;
 Object meta;
 string parent="model.visual.";
 Tower(string dir):meta(dir+"/vision_meta.json"){
  check(meta["format"].str()=="qwen4-vision-packed-1","vision pack format");
  weights.read(dir+"/vision_packed.safetensors");tables.read(dir+"/luts.safetensors");
 }
 const B* dense(string name,int n)const{
  auto&t=weights[parent+name];check(t.dtype=="BF16"&&t.bytes==size_t(n)*2,"bad dense shape: "+name);return t.as<B>();
 }
 BF unpack(const string&key,int k,int m)const{
  const string name=parent+key;
  J desc=meta["linears"][name];string fmt=desc["fmt"].str();
  int b=desc["block_size"].val();
  check(b==min(128,k&-k)&&desc["shape"].at(0).val()==m&&desc["shape"].at(1).val()==k,"vision shape "+key);
  auto&codes=weights[name+".codes"];auto&sc=weights[name+".scales"];auto&sg=weights[name+".in_sign_bits"];
  check(sc.bytes==size_t(m)*2&&sc.dtype=="F16"&&sg.bytes==size_t(k)/8,"scales/signs");
  auto&t=tables[desc["lut_key"].str()];bool lm=fmt=="lm6";
  check(t.dim()==(lm?64:4096)&&(t.dtype=="F32"||t.dtype=="F16"),"lut size");
  Vec lut(t.dim()),sign(k);
  for(int j=0;j<t.dim();j++)lut[j]=t.dtype=="F32"?t.as<float>()[j]:float(t.as<Half>()[j]);
  for(int j=0;j<k;j++)sign[j]=((sg.p[j>>3]>>(j&7))&1)?1.f:-1.f;
  const map<string,IDs> steps={{"rtr2",{2}},{"rtr2p25",{2,2,2,3}},{"rtr2p5",{2,3}},{"rtr2p75",{2,3,3,3}},{"rtr3",{3}},{"rtr4",{4}},{"lm6",{6}}};
  const auto& seq=steps.at(fmt);
  IDs pos(k);int bits=0;for(int j=k-1;j>=0;j--){pos[j]=lm?j*6:bits;bits+=seq[j%seq.size()];}
  const int stride=(bits+31)/32,mask=t.dim()-1;
  check(codes.bytes==size_t(m)*stride*4&&codes.dtype=="I32","packed matrix length");
  const int rest=bits%32;const float scale=1.f/sqrtf(b);
  BF out(size_t(k)*m);
  #pragma omp parallel for schedule(static)
  for(int row=0;row<m;row++){
   auto w=codes.as<uint32_t>()+row*stride;auto y=out.data()+size_t(row)*k;
   alignas(64) float tmp[128];const float fac=float(sc.as<Half>()[row])*scale;
   for(int base=0;base<k;base+=b){
    for(int j=0;j<b;j++){
     int p=pos[base+j],s=p>>5;
     uint64_t pair=w[s];if(s+1<stride)pair|=uint64_t(w[s+1])<<32;
     if(rest&&s+2>=stride)pair&=(1ULL<<(bits-32*s))-1;
     tmp[j]=lut[(pair>>(p&31))&mask];
    }
    for(int d=1;d<b;d*=2)for(int j=0;j<b;j+=2*d){
     #pragma omp simd
     for(int t=0;t<d;t++){float a=tmp[j+t],z=tmp[j+t+d];tmp[j+t]=a+z;tmp[j+t+d]=a-z;}
    }
    for(int j=0;j<b;j++)y[base+j]=pack(tmp[j]*fac*sign[base+j]);
   }
  }
  return out;
 }
 Vec linear(const Vec&x,string name,int k,int m,bool proj=false)const{
  int n=x.size()/k;check(size_t(n)*k==x.size(),"linear input length");
  auto bias=dense(name+".bias",m);BF w,src(x.size());Vec y(n*m);
  if(!proj)w=unpack(name,k,m);
  auto a=proj?dense(name+".weight",m*k):w.data();
  for(size_t i=0;i<x.size();i++)src[i]=pack(x[i]);
  check(dnnl_gemm_bf16bf16f32('N','T',n,m,k,1,src.data(),k,a,k,0,y.data(),m)==0,"oneDNN BF16 GEMM");
  #pragma omp parallel for
  for(int i=0;i<n;i++)for(int j=0;j<m;j++)y[i*m+j]=r16(y[i*m+j]+bf16(bias[j]));
  return y;
 }
 Vec norm(const Vec&x,string name)const{
  const B* weight=dense(name+".weight",C),*bias=dense(name+".bias",C);
  Vec y(x.size());int n=x.size()/C;
  #pragma omp parallel for
  for(int i=0;i<n;i++){
   auto p=x.data()+i*C;double mean=0,ss=0;
   for(int j=0;j<C;j++){mean+=p[j];ss+=p[j]*p[j];}mean/=C;
   float inv=1.f/sqrtf(max(0.,ss/C-mean*mean)+1e-6f);
   for(int j=0;j<C;j++)y[i*C+j]=r16((p[j]-float(mean))*inv*bf16(weight[j])+bf16(bias[j]));
  }
  return y;
 }
 // For each 2x2 spatial merge group, place its 4 patches consecutively.
 Vec patches(const string&rgb,int h,int w,Vec&rot)const{
  int n=h*w;Vec x(n*1536);rot.resize(n*72);vector<int> ys(n),xs(n);
  for(int i=0;i<n;i++){
   int y=ys[i]=i/4/(w/2)*2+(i/2)%2,z=xs[i]=i/4%(w/2)*2+i%2;
   for(int j=0;j<36;j++){
    float phase=(j<18?y:z)*powf(10000.f,-float(j%18)/18);
    rot[i*72+j]=cosf(phase);rot[i*72+36+j]=sinf(phase);
   }
   for(int c=0;c<3;c++)for(int v=0;v<256;v++){
    int p=((16*y+v/16)*w*16+16*z+v%16)*3+c;
    float a=(uint8_t(rgb[p])/255.f-.5f)*2;
    x[i*1536+c*512+v]=x[i*1536+c*512+v+256]=a;
   }
  }
  auto y=linear(x,"patch_embed.proj",1536,C,true);auto table=dense("pos_embed.weight",48*48*C);
  for(int i=0;i<n;i++){
   float u=ys[i]*47.f/(h-1),v=xs[i]*47.f/(w-1);int a=int(u),b=int(v);u-=a;v-=b;
   for(int j=0;j<C;j++){
    float s=0;
    for(int dy=0;dy<2;dy++)for(int dx=0;dx<2;dx++)
     s+=(dy?u:1-u)*(dx?v:1-v)*bf16(table[(min(47,a+dy)*48+min(47,b+dx))*C+j]);
    y[i*C+j]=r16(y[i*C+j]+r16(s));
   }
  }
  return y;
 }
 Vec attention(Vec qkv,const Vec&rot,int n)const{
  Vec out(n*C);
  #pragma omp parallel for schedule(static)
  for(int i=0;i<n;i++){
   for(int head=0;head<2*H;head++){
    auto a=qkv.data()+i*3*C+head*D;
    for(int j=0;j<36;j++){
     float l=a[j],r=a[j+36],c=rot[i*72+j],s=rot[i*72+36+j];
     a[j]=r16(l*c-r*s);a[j+36]=r16(r*c+l*s);
    }
   }
  }
  #pragma omp parallel for schedule(static)
  for(int h=0;h<H;h++){
   Vec score(n);
   auto p=qkv.data()+D*h;
   for(int i=0;i<n;i++){
    float mx=-INFINITY;
    for(int j=0;j<n;j++){
     auto q=p+i*3*C;auto k=p+j*3*C+C;float s=0;
     #pragma omp simd reduction(+:s)
     for(int z=0;z<D;z++)s+=q[z]*k[z];
     score[j]=s*(1.f/sqrtf(D));mx=max(mx,score[j]);
    }
    float total=0;for(auto&t:score){t=expf(t-mx);total+=t;}
    auto a=out.data()+i*C+h*D;
    for(int j=0;j<n;j++){
     auto v=p+j*3*C+2*C;float f=score[j]/total;
     #pragma omp simd
     for(int z=0;z<D;z++)a[z]+=f*v[z];
    }
    for(int z=0;z<D;z++)a[z]=r16(a[z]);
   }
  }
  return out;
 }
 void add(Vec&x,const Vec&y){check(x.size()==y.size(),"residual");for(size_t i=0;i<x.size();i++)x[i]=r16(x[i]+y[i]);}
 Vec run(const string&rgb,int h,int w){
  Vec rot,x=patches(rgb,h,w,rot);
  for(int l=0;l<27;l++){
   string b="blocks."+to_string(l)+".";
   auto qkv=linear(norm(x,b+"norm1"),b+"attn.qkv",C,C*3);
   add(x,linear(attention(move(qkv),rot,h*w),b+"attn.proj",C,C));
   auto y=linear(norm(x,b+"norm2"),b+"mlp.linear_fc1",C,F);
   #pragma omp parallel for
   for(size_t i=0;i<y.size();i++){float v=y[i];y[i]=r16(.5f*v*(1+tanhf(.7978845608f*(v+.044715f*v*v*v))));}
   add(x,linear(y,b+"mlp.linear_fc2",F,C));
  }
  auto y=linear(norm(x,"merger.norm"),"merger.linear_fc1",4*C,4*C);
  for(auto&v:y)v=r16(.5f*v*(1+erff(v*.7071067812f)));
  return linear(y,"merger.linear_fc2",4*C,2048);
 }
};
int main(int argc,char**argv)try{
 double start=now();omp_set_dynamic(0);
 check(argc==3,"vit WIDTH HEIGHT < pixels.rgb > embeds.f32");
 int w=stoi(argv[1]),h=stoi(argv[2]);
 check(w>=32&&h>=32&&w<=2048&&h<=2048&&w%32==0&&h%32==0&&w*h<=1024*1024,"image bounds");
 string rgb(3*w*h,0);cin.read(rgb.data(),rgb.size());check(size_t(cin.gcount())==rgb.size(),"short pixels");
 Tower tower(env("VISION","/tmp/vision"));
 auto v=tower.run(rgb,h/16,w/16);
 for(float z:v)check(isfinite(z),"nonfinite visual embedding");
 cout.write(reinterpret_cast<const char*>(v.data()),v.size()*4);
 cerr<<"{\"tokens\":"<<v.size()/2048<<",\"seconds\":"<<now()-start<<",\"rssMiB\":"<<rss()/1024.<<"}\n";
 return 0;
}catch(exception const&e){cerr<<e.what()<<endl;return 1;}
