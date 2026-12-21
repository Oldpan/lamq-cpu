#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <immintrin.h>
#include <numeric>
#include <memory>
#include <map>
#include <unordered_map>
#include <string>
#include <stdexcept>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <malloc.h>
#include <omp.h>
using namespace std;
using Byte=unsigned char;
using Half=_Float16;
// Large vector loads should not span two cache lines on every FMA.
template<class T> struct CacheAligned{
 using value_type=T;
 CacheAligned()=default;
 template<class U> CacheAligned(const CacheAligned<U>&) noexcept {}
 T* allocate(size_t count){
  if(count>size_t(-1)/sizeof(T))throw bad_alloc();
  return static_cast<T*>(::operator new(sizeof(T)*count,align_val_t(64)));
 }
 void deallocate(T* p,size_t){::operator delete(p,align_val_t(64));}
 template<class U> bool operator==(const CacheAligned<U>&)const noexcept{return true;}
 template<class U> bool operator!=(const CacheAligned<U>&)const noexcept{return false;}
};
using Vec=vector<float,CacheAligned<float>>;
using IDs=vector<int>;
using i64=int64_t;
using u64=uint64_t;
void check(bool ok,const string& msg){if(!ok)throw runtime_error(msg);}
string env(const char*k,const string& d){const char* v=getenv(k);return v?v:d;}
double now(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
long rss(){rusage u;getrusage(RUSAGE_SELF,&u);return u.ru_maxrss;}
string prefix(int n){return "layer_"+string(n<10?"0":"")+to_string(n);}
const string root=env("WEIGHTS","weights")+"/",hot=env("HOT","/tmp/lamq-hot")+"/";
string contents(string path){ifstream f(path,ios::binary);check(bool(f),path);return string(istreambuf_iterator<char>(f),{});}
// json-c stable C API. Views never outlive the root Object.
extern "C" {
struct json_object;
struct json_object_iterator {const void* opaque;};
using JP=json_object*;
using Iter=json_object_iterator;
JP json_tokener_parse(const char*);
JP json_object_from_file(const char*);
JP json_object_object_get(JP,const char*);
size_t json_object_array_length(JP);
JP json_object_array_get_idx(JP,size_t);
const char* json_object_get_string(JP);
int64_t json_object_get_int64(JP);
int json_object_put(JP);
Iter json_object_iter_begin(JP);Iter json_object_iter_end(JP);
void json_object_iter_next(Iter*);
const char* json_object_iter_peek_name(const Iter*);
JP json_object_iter_peek_value(const Iter*);
int json_object_iter_equal(const Iter*,const Iter*);
}
struct J {
 JP obj;
 J(JP x):obj(x){check(x,"missing JSON value");}
 J operator[](const string &k)const{auto s=json_object_object_get(obj,k.c_str());if(!s)throw runtime_error("missing key "+k);return J(s);}
 J at(int i)const{return J(json_object_array_get_idx(obj,i));}
 i64 val()const{return json_object_get_int64(obj);}
 string str()const{return json_object_get_string(obj);}
 int size()const{return int(json_object_array_length(obj));}
 template<class F>void each(F f)const{
  auto a=json_object_iter_begin(obj),b=json_object_iter_end(obj);
  for(;!json_object_iter_equal(&a,&b);json_object_iter_next(&a))f(string(json_object_iter_peek_name(&a)),J(json_object_iter_peek_value(&a)));
 }
};
struct Object:J{
 Object(string file):J(json_object_from_file(file.c_str())){}
 Object(JP j):J(j){}
 ~Object(){json_object_put(obj);}
 Object(const Object&)=delete;
};
struct Mapping {
 int fd=-1;size_t size=0; const Byte *p=nullptr;
 Mapping()=default;Mapping(const Mapping&)=delete;
 void openfile(const string& path,bool resident=false,bool map_file=true){
  fd=::open(path.c_str(),O_RDONLY|O_CLOEXEC);check(fd>=0,"open "+path);
  struct stat st{};check(fstat(fd,&st)==0 && st.st_size>0,"size "+path);size=st.st_size;
  if(!resident)posix_fadvise(fd,0,0,POSIX_FADV_RANDOM);
  if(!map_file)return;
  p=(const Byte*)mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);check(p!=MAP_FAILED,"mmap "+path);
  madvise((void*)p,size,resident?MADV_WILLNEED:MADV_RANDOM);
  if(resident){for(size_t i=0;i<size;i+=4096)(void)*(const volatile Byte*)(p+i);}
 }
 void discard(){if(madvise((void*)p,size,MADV_DONTNEED))throw runtime_error("madvise");}
 ~Mapping(){if(p&&p!=MAP_FAILED)munmap((void*)p,size);if(fd>=0)close(fd);}
};
struct Tensor{
 const Byte* p=nullptr;size_t bytes=0;string dtype;vector<int> shape;
 int dim(int i=0)const{return shape.at(i);}
 template<class T>const T* as()const{return reinterpret_cast<const T*>(p);}
};
struct Store:Mapping{
 unordered_map<string,Tensor> table;
 void read(string path,bool resident=true){
  openfile(path,resident);u64 n;check(size>=8,"bad header");memcpy(&n,p,8);
  check(n<=size-8 && n<=128*1024*1024,"bad header length");
  Object h(json_tokener_parse(string((const char*)p+8,n).c_str()));
  h.each([&](string k,J a){
   if(k=="__metadata__")return;
   auto offsets=a["data_offsets"];size_t lo=offsets.at(0).val(),hi=offsets.at(1).val();
   check(lo<=hi && hi<=size-8-n,"offsets "+k);
   auto &t=table[k];t.p=p+8+n+lo;t.bytes=hi-lo;t.dtype=a["dtype"].str();
   auto sh=a["shape"];for(int i=0;i<sh.size();++i)t.shape.push_back(sh.at(i).val());
  });
 }
 const Tensor& operator[](const string& k)const{auto i=table.find(k);if(i==table.end())throw runtime_error("missing tensor "+k);return i->second;}
};
struct Job { const Byte* code;const Half* sc;const float* lut;i64 k,first,t;};
struct Expert {const Byte* gu; const Half* gs; const float* gl; i64 g;
 const Byte* dn;const Half* ds;const float* dl;i64 d;
 const Byte* signs;i64 off,length;};
struct Bucket {i64 fmt,stride,base;const float* lut;const int8_t* signs;};
extern "C" {
void initialize(const float*,const float*,const float*);
void pool_start(int);void pool_stop();
void mm(const float*,float*,const Byte*,const Half*,const float*,int,int,int,int);
void grouped(const float*,float*,const Job*,int,int,int);
void ppgroup(const float*,float*,const Job*,int,int,int);
void fwht(float*,int,int);
void delta(float*,const float*,const float*,const float*,const float*,const float*,float*,int);
void hint(const Expert*,const i64*,int);
int access8(const Expert*,const i64*,Job*,float*,int);
void proj(const float*,float*,const Byte*,const Half*,const float*,const int8_t*,int,int,int);
int ple_batch(int,int,const i64*,const Byte*,const uint32_t*,const Bucket*,int,float*);
void conv1(float*,const float*,const float*,float*,int,int);
int issue(int,const i64*,int,Byte*,int);
}
float bf16(uint16_t h){uint32_t b=uint32_t(h)<<16;float x;memcpy(&x,&b,4);return x;}
// Only verification and incremental MTP use these entry points.
static bool tiled=false,verifying=false;
extern "C" void verify_gdn(float*,float**,const float*,const float*,const float*,const float*,const float*,float*,int);
extern "C" void batchmm(const float*,float*,const Byte*,const Half*,const float*,int,int,int,int);
extern "C" void batchgroup(const float*,float*,const Job*,int,int,int);
extern "C" int populate_jobs(const i64*,int);
extern "C" void ranges(int,void(*)(void*,int),void*);
template<typename Body> inline void head_jobs(int count, Body fn){
 ranges(count,[](void*ctx,int j){(*static_cast<Body*>(ctx))(j);},&fn);
}
struct Linear{
 int n=0,m=0,k=0;const Byte *code=nullptr;const Half *scale=nullptr;const float*lut=nullptr;const int8_t *signs=nullptr;
 void dense(const Tensor&t){
  n=t.dim(1);m=t.dim();k=t.dtype=="BF16"?17:16;code=t.p;
  check(t.bytes==size_t(n)*m*2 && (t.dtype=="BF16"||t.dtype=="F16"),"bad dense");
 }
 void load(Store&s,const string& p,string fmt,Store& tables){
  if(fmt=="fp16"){dense(s[p+"dense"]);return;}
  k=fmt.back()-'0';auto &a=s[p+"codes"],&b=s[p+"scales"],&c=s[p+"s_in"];
  code=a.p;scale=b.as<Half>();signs=c.as<int8_t>();m=b.dim();n=c.dim();
  lut=(s.table.count(p+"lut")?s[p+"lut"]:tables[fmt]).as<float>();
  check(a.bytes*8==size_t(n)*m*k&&b.bytes==2ull*m&&c.bytes==size_t(n)&&n%64==0&&n<=8192,"bad linear "+p);
 }
 Vec operator()(const Vec& x)const{
  int t=x.size()/n;Vec y(size_t(t)*m);check(t>0&&x.size()==size_t(t)*n,"linear shape");
  if(signs&&t==1)proj(x.data(),y.data(),code,scale,lut,signs,m,n,k);
  else {
   Vec rot;if(signs){rot.resize(x.size());for(int i=0;i<t;i++)for(int j=0;j<n;j++)rot[i*n+j]=x[i*n+j]*signs[j];fwht(rot.data(),t,n);}
   auto data=signs?rot.data():x.data();
   if(tiled && t>1){
    for(int r=0;r<t;r+=4)batchmm(data+r*n,y.data()+r*m,code,scale,lut,min(t-r,4),m,n,k);
   }else mm(data,y.data(),code,scale,lut,t,m,n,k);
  }
  return y;
 }
};
