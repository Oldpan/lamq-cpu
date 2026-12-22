#pragma once
// Select by projection width AND routed token count on AMD. Preserve v15's
// tables elsewhere and allow explicit overrides for controlled comparisons.
namespace host16 {
static const bool zen=[](){
 auto p=std::getenv("V16_ZEN");
 return p?*p=='1':bool(__builtin_cpu_is("amd"));
}();
static const bool pairs=(!zen||std::getenv("V14_PAIRS"))?xeon::pairs:false;
static const bool tune_direct=zen&&!std::getenv("V14_DIRECT");
inline bool direct_lut(const Job& z,int n){
 if(!tune_direct)return xeon::direct_lut(z,n);
 return n==2048&&(z.k==4||(z.k==3&&z.t>=3));
}
using xeon::run;
using xeon::unpack;
}
