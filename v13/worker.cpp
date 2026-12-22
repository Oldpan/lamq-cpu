#include "mtp.hpp"
#ifdef LAMQ_V14
#include "../v14/policy.hpp"
#endif
#ifdef LAMQ_PROFILE
#include "../v16/profile.hpp"
#endif
#include <sstream>
#include <random>
// One pinned prefix. Prefix KV and complete QSA groups stay in their original
// rows. New requests may write only after those rows. Roll back GDN, n-grams,
// convolution history and the incomplete QSA group before appending.
struct Tail {
 Vec conv,ple,state;float raw[8][128]{},phase[8][64]{};
 void take(const Layer& l){
  conv=l.conv_hist;ple=l.ple_hist;state=l.state;
  memcpy(raw,l.qsa.raw,sizeof raw);memcpy(phase,l.qsa.phase,sizeof phase);
 }
 void apply(Layer& l,int n) const{
  l.conv_hist=conv;l.ple_hist=ple;l.state=state;
  memcpy(l.qsa.raw,raw,sizeof raw);memcpy(l.qsa.phase,phase,sizeof phase);
  if(l.kv.base){check(l.kv.used>=n,"overwritten KV");l.kv.used=n;}
 }
};
struct Prefix {
 Frame frame;
 IDs ids;Tail layers[41];Vec hidden,logits;int one=248044,two=248044;
 void save(Model&m,Draft&d,const IDs&all,Vec const&z){
  check(m.pos>=2&&m.pos==d.pos+1,"snapshot position");
  ids.assign(all.begin(),all.begin()+m.pos);
  if(m.frame.begin>=0&&m.frame.begin<m.pos)frame=m.frame;else frame=Frame{};
  one=m.ngram.prev1;two=m.ngram.prev2;
  for(int i=0;i<40;i++)layers[i].take(m.layers[i]);
  layers[40].take(d.l);hidden.assign(m.hidden.end()-8192,m.hidden.end());logits=z;
 }
 bool matches(const IDs&seq)const{
  return !ids.empty()&&ids.size()<=seq.size()&&equal(ids.begin(),ids.end(),seq.begin());
 }
 void restore(Model&m,Draft&d)const{
  m.pos=ids.size();d.pos=max(0,m.pos-1);m.ngram.prev1=one;m.ngram.prev2=two;
  for(int i=0;i<40;i++)layers[i].apply(m.layers[i],m.pos);
  layers[40].apply(d.l,d.pos);m.hidden=hidden;
 }
};
#ifdef LAMQ_V15
#include "../v15/sessions.hpp"
#endif
string unhex(string const&s){
 check(s.size()%2==0,"invalid input");string t;
 auto digit=[](char c){if(c>='0'&&c<='9')return c-'0';check(c>='a'&&c<='f',"bad hex");return c-'a'+10;};
 for(size_t i=0;i<s.size();i+=2)t.push_back(char(digit(s[i])*16+digit(s[i+1])));return t;
}
int choose(const Vec&z,int row,int seed,mt19937&g){
 if(seed<0)return max_id(z,row);
 // Suite B: T=1, top_k=20, top_p=0.95. Drafts remain deterministic;
 // every emitted token uses a fresh sample from the target distribution.
 const float* x=z.data()+size_t(row)*VOC;
 IDs a(VOC);iota(a.begin(),a.end(),0);
 partial_sort(a.begin(),a.begin()+20,a.end(),[x](int i,int j){return x[i]==x[j]?i<j:x[i]>x[j];});
 double c[20],sum=0;for(int i=0;i<20;i++)c[i]=(sum+=exp(double(x[a[i]])-x[a[0]]));
 int last=0;while(last<19&&c[last]<.95*sum)last++;
 double u=generate_canonical<double,53>(g)*c[last];
 return a[lower_bound(c,c+last+1,u)-c];
}
int main()try{
#ifdef LAMQ_V14
 const int tg=threads_from("DECODE_THREADS",8);
 omp_set_dynamic(0);omp_set_num_threads(threads_from("OMP_NUM_THREADS",9));cache.limit=0;
 const bool profile=env("V14_PROFILE","0")=="1";
 const string modeSetting=env("V14_DEPTH","auto");
#else
 const int tg=8;omp_set_dynamic(0);omp_set_num_threads(9);cache.limit=0;
#endif
 context_cap=65536;Tokenizer tok;
 for(auto &it:tok.added)tok.words[it.second]=it.first;
 Model m(tg);Draft d(m);Prefix saved,blank;
#ifdef LAMQ_V15
 Sessions sessions;
#endif
 cout<<"READY"<<endl;string s;
 while(getline(cin,s)){
  double begin=now();istringstream in(s);int limit,seed,hide,mode,bound;string buf;
  if(s=="RESET"){
#ifdef LAMQ_V15
   sessions.clear();
#endif
   saved=Prefix{};cout<<"RESET"<<endl;continue;
  }
  check(bool(in>>limit>>seed>>hide>>mode>>bound>>buf),"invalid request");
  int h=0,w=0;in>>h>>w;
  check(h>=0&&w>=0&&h<=64&&w<=64&&h*w<=1024,"invalid frame dimensions");
  m.frame=Frame{};m.frame.h=h;m.frame.w=w;
  if(h*w){
   m.frame.pixels.resize(h*w*2048);
   cin.read(reinterpret_cast<char*>(m.frame.pixels.data()),size_t(h)*w*2048*4);
   check(bool(cin),"short frame");
  }
  auto text=unhex(buf);IDs ids=tok.encode(text);int n=ids.size();
  if(!m.frame.bind(ids)){cout<<"E image_grid"<<endl;continue;}
  if(limit==0){cout<<"N "<<n<<endl;continue;}
  if(limit<1||n<2||n+limit>context_cap){cout<<"E context_length"<<endl;continue;}
  int cut=0;
  if(bound>0&&bound<=int(text.size())){
   IDs pre=tok.encode(text.substr(0,bound));int l=min(pre.size(),ids.size());
   while(cut<l&&pre[cut]==ids[cut])cut++;
   if(cut<2)cut=0;
  }
  // 0 baseline, 1 pinned prefix, 2 previous prompt + extend,
  // 3 cache read-only on hit, otherwise establish the given boundary.
#ifdef LAMQ_V15
  // 4 chat: committed output first, prefill fallback if the history changed.
  string session;in>>session;
  if(session.size()>64){cout<<"E session"<<endl;continue;}
  sessions.select(session,m,d,saved);
  const bool chat=mode==4&&!bound&&!hide&&!h&&!w;
  if(mode==4)mode=2;
  const bool resume=chat&&sessions.matches(ids);
  sessions.live.clear();
#endif
  bool hit=mode&&saved.matches(ids)&&(!cut||saved.ids.size()==size_t(cut));
  // A nonterminal prefix has no output projection. Recompute if it
  // subsequently becomes the entire request and needs standalone logits.
  if(hit&&((saved.frame.begin>=0)||(m.frame.begin>=0&&m.frame.begin<int(saved.ids.size())))&&!saved.frame.same(m.frame))hit=false;
  if(hit&&n==int(saved.ids.size())&&saved.logits.empty())hit=false;
  if(!hit)saved=Prefix{};
  met.reset();tiled=false;verifying=false;
#ifdef LAMQ_PROFILE
  Profile metrics;
#endif
#ifdef LAMQ_V15
  if(resume){
   check(m.pos==d.pos+1&&m.pos<n,"invalid live offset");
  }else
#endif
  (hit?saved:blank).restore(m,d);
  const int reused=m.pos;
  int end1=cut?cut:n;Vec first;
  if(m.pos==n){first=saved.logits;check(!first.empty(),"empty saved scores");}
  auto prefill=[&](int end){
   if(m.pos>=end)return;
   if(m.pos>0)d.sync({ids[m.pos]},m.hidden.data()+m.hidden.size()-8192);
   while(m.pos<end){
    int lo=m.pos,hi=min(end,lo+512);if(end-hi==1)--hi;
    if(hi-lo==1)tiled=true;
    first=m.forward(IDs(ids.begin()+lo,ids.begin()+hi),false,hi==n);
    if(tiled){pool_stop();tiled=false;}
    d.sync(IDs(ids.begin()+lo+1,ids.begin()+min(hi+1,end)),m.hidden.data());
   }
  };
  if(!hit&&cut&&cut<n){
   prefill(end1);
   if(mode)saved.save(m,d,ids,first);
  }
  prefill(n);
  if(mode&&(!cut||cut==n)&&(!hit||mode==2))saved.save(m,d,ids,first);
  check(m.pos==n&&d.pos==n-1,"PP position");
  mt19937 rng(seed);int count=0,offers=0,accepted=0,thought=0;
  double ttft=0;int pending=-1;
  auto emit=[&](const Vec&z,int row){
#ifdef LAMQ_TRACE_TARGET
   // Test-only trace on fd 3. Record only target rows that actually emit,
   // in exactly the same order even if proposal counts differ.
   const char* ptr=reinterpret_cast<const char*>(z.data()+size_t(row)*VOC);
   for(size_t left=sizeof(float)*VOC;left;){
    ssize_t done=write(3,ptr,left);
    if(done<0&&errno==EINTR)continue;
    check(done>0,"logit trace write");ptr+=done;left-=done;
   }
#endif
   int id=choose(z,row,seed,rng);count++;
#ifdef LAMQ_V15
   if(chat)ids.push_back(id);
#endif
   if(count==1)ttft=now()-begin;
   if(count==1||count%128==0)cout<<"P "<<count<<" "<<now()-begin<<endl;
   if(hide){if(id==248069)hide=0;else if(!is_end(id))thought++;}
   else if(!is_end(id)){
    auto &w=tok.words.at(id);string hex;const char *c="0123456789abcdef";
    for(unsigned char b:w){hex+=c[b>>4];hex+=c[b&15];}
    cout<<"T "<<count<<" "<<id<<" "<<hex<<'\n'<<flush;
   }
   return id;
  };
#ifdef LAMQ_V14
#ifdef LAMQ_PROFILE
  metrics.prompt();
#endif
  ProposalDepth policy(modeSetting);
  double ppGroup=met.group,ppIo=met.access,ppAttn=met.attention;
  if(profile)met.reset();
#endif
  pending=emit(first,0);tiled=true;
  while(count<limit&&!is_end(pending)){
#ifdef LAMQ_V14
   int budget=policy.budget(limit-count);
#else
   int budget=min(2,limit-count-1);
#endif
#ifdef LAMQ_PROFILE
   double roundStart=now();Costs beforeDraft;
#endif
   IDs inputs={pending};int base=d.pos;
   if(budget){
    check(base+1==m.pos,"draft offset");pool_start(tg);
    Vec h(m.hidden.end()-8192,m.hidden.end());
    for(int j=0;j<budget;j++){int t=d.predict(inputs.back(),h);inputs.push_back(t);if(is_end(t))break;}
   }
#ifdef LAMQ_V15
   // The final non-speculative step still needs a draft KV row for reuse.
   if(chat&&!budget)d.sync(inputs,m.hidden.data()+m.hidden.size()-8192);
#endif
#ifdef LAMQ_PROFILE
   metrics.draft.add(beforeDraft);double targetStart=now();metrics.propose+=targetStart-roundStart;Costs beforeMain;
#endif
   Vec z=m.forward(inputs,inputs.size()>1);
#ifdef LAMQ_PROFILE
   metrics.main.add(beforeMain);double syncStart=now();metrics.verify+=syncStart-targetStart;
#endif
   int k=inputs.size()-1,ok=0;
   for(int j=0;j<=k;j++){
    pending=emit(z,j);if(j==k||pending!=inputs[j+1])break;
    ok++;if(is_end(pending))break;
   }
   if(k){
    m.commit(inputs,ok+1);d.truncate(base+1);
    bool syncNext=count<limit&&!is_end(pending);
#ifdef LAMQ_V15
    syncNext|=chat;
#endif
    if(ok&&syncNext)d.sync(IDs(inputs.begin()+1,inputs.begin()+ok+1),m.hidden.data());
   }
#ifdef LAMQ_V14
#ifdef LAMQ_PROFILE
   metrics.resync+=now()-syncStart;metrics.record(k,ok,now()-roundStart);
#endif
   policy.observe(ok,k);
#endif
   offers+=k;accepted+=ok;
  }
#ifdef LAMQ_V15
  if(chat){
   // Typically one emitted token is still pending. An accepted EOS can
   // already be in KV. Only advertise rows actually committed by target.
   check(m.pos==d.pos+1&&m.pos>=n&&size_t(m.pos)<=ids.size(),"chat position");
   ids.resize(m.pos);sessions.live=move(ids);
  }
#endif
  auto elapsed=now()-begin;
#ifdef LAMQ_PROFILE
  metrics.report(ttft,elapsed,n-reused,count);
#endif
#ifdef LAMQ_V14
  if(profile){
   cerr<<setprecision(8)<<"profile pp_gu_dn="<<ppGroup<<" pp_access="<<ppIo<<" pp_attn="<<ppAttn
       <<" gu_dn="<<met.group<<" access="<<met.access<<" attn="<<met.attention
       <<" moe="<<met.moe<<" head="<<met.head<<" depth_rounds="
       <<policy.rounds[1]<<","<<policy.rounds[2]<<","<<policy.rounds[3]<<endl;
  }
#endif
  pool_stop();tiled=false;stage.wait();if(m.prev){m.prev->discard();m.prev=nullptr;}
  cout<<setprecision(10)<<"D "<<n<<" "<<reused<<" "<<count<<" "<<thought<<" "<<ttft<<" "<<elapsed<<" "<<rss()<<" "<<accepted<<" "<<offers<<" "<<is_end(pending)<<" "<<saved.ids.size()<<endl;
 }
 return 0;
}catch(exception const&e){cerr<<e.what()<<endl;return 1;}
