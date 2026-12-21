// No inference. Estimate a cold-prompt budget from recorded chunk timings.
#include "token.hpp"
int main(int argc,char**argv)try{
 string path="v11/results/v10-32768.json",raw,question;
 double budget=600,margin=60;
 for(int i=1;i<argc;++i){
  string k=argv[i];auto arg=[&](){check(++i<argc,"missing value for "+k);return string(argv[i]);};
  if(k=="--trace")path=arg();
  else if(k=="--seconds")budget=stod(arg());
  else if(k=="--margin")margin=stod(arg());
  else if(k=="--raw")raw=arg();
  else if(k=="--help"){cout<<"v11/budget [--trace trace.json] [--seconds 600] [--margin 60] [--raw templated_file | question]\n";return 0;}
  else {check(question.empty()&&k.rfind("--",0)!=0,"unknown parameter");question=k;}
 }
 check(raw.empty()||question.empty(),"pass one prompt only");
 check(isfinite(budget)&&budget>0&&isfinite(margin)&&margin>=0&&margin<budget,"invalid budget or margin");
 Object log(path);
 auto ends=log["chunk_ends"],time=log["chunk_elapsed"];
 check(ends.size()&&time.size()==ends.size(),"invalid trace");
 vector<double> T{0.};vector<int> N{0};
 for(int i=0;i<ends.size();++i){
  double t=stod(time.at(i).str());int n=ends.at(i).val();
  check(isfinite(t)&&t>T.back()&&n>N.back()&&n<=65536,"invalid trace values");
  N.push_back(n);T.push_back(t);
 }
 check(N.back()==log["ids"].size(),"incomplete trace");
 cout<<fixed<<setprecision(3)<<"trace="<<path<<" seconds="<<budget<<" margin="<<margin
     <<" (prefix timings; excludes tokenization, loading and queueing)\n";
 auto safe=upper_bound(T.begin(),T.end(),budget-margin)-T.begin()-1;
 auto lo=upper_bound(T.begin(),T.end(),budget)-T.begin()-1;
 cout<<"with_margin_tokens="<<N[safe]<<" prefix_s="<<T[safe]<<"\n";
 cout<<"last_under_tokens="<<N[lo]<<" prefix_s="<<T[lo]<<"\n";
 if(lo+1<(int)N.size()){
  auto hi=lo+1;
  cout<<"first_over_tokens="<<N[hi]<<" prefix_s="<<T[hi]<<"\n";
  cout<<"linear_estimate_tokens="<<floor(N[lo]+(budget-T[lo])*(N[hi]-N[lo])/(T[hi]-T[lo]))<<"\n";
 }else cout<<"budget beyond trace; no extrapolation\n";
 if(!raw.empty()||!question.empty()){
  Tokenizer tok;
  auto n=tok.encode(raw.empty()?prompt(question):contents(raw)).size();
  cout<<"input_tokens="<<n<<" within_margin="<<(n>=2&&n<=size_t(N[safe])?"yes":"no");
  if(n>=2&&n<=size_t(N.back())){
   auto h=lower_bound(N.begin(),N.end(),(int)n)-N.begin();
   cout<<" estimated_prefix_s="<<T[h-1]+(n-N[h-1])*(T[h]-T[h-1])/(N[h]-N[h-1]);
  }else cout<<" outside_trace";
  cout<<'\n';
 }
 return 0;
}catch(const exception&e){cerr<<e.what()<<endl;return 1;}
