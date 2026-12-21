#include "mtp.hpp"
struct Trace {
 IDs proposed,accepted,chosen;vector<double> seconds;
 double draft=0,verify=0,commit=0;
};
int main(int argc,char**argv)try{
 int limit=65,depth=2,cap=0,chunk=512;
 int pp=stoi(env("OMP_NUM_THREADS","9")),tg=stoi(env("DECODE_THREADS","8"));
 string raw,question,stats,logitsfile;bool cold=false,quiet=false;
 for(int i=1;i<argc;i++){
  string k=argv[i];auto arg=[&](){check(i+1<argc,"missing value for "+k);return string(argv[++i]);};
  if(k=="--kv"){
   string mode=arg();check(mode=="fp32"||mode=="int8","--kv fp32|int8");int8_kv=mode=="int8";
  }else if(k=="--chunk")chunk=stoi(arg());else if(k=="--kv-dir")kv_dir=arg();
  else if(k=="--raw")raw=arg();else if(k=="--depth")depth=stoi(arg());else if(k=="-n")limit=stoi(arg());
  else if(k=="--cache-mib")cap=stoi(arg());else if(k=="--stats")stats=arg();
  else if(k=="--logits")logitsfile=arg();else if(k=="--cold")cold=true;else if(k=="--quiet")quiet=true;
  else if(k=="--threads")tg=stoi(arg());else if(k=="--pp-threads")pp=stoi(arg());
  else if(k=="--help"){cout<<"lamq [question | --raw file] [--kv fp32|int8] [--chunk 16..1024] [--kv-dir DIR] [--depth 0..3] [-n N] [--cache-mib N] [--stats file] [--threads N] [--pp-threads N] [--cold] [--quiet] [--logits file]\n";return 0;}
  else{check(question.empty()&&k.rfind("--",0)!=0,"unknown option "+k);question=k;}
 }
 check((!raw.empty())!=(!question.empty()),"provide text or --raw");
 check(pp>=1&&pp<=256&&tg>=1&&tg<=256&&depth>=0&&depth<=3&&cap>=0&&cap<=16384,"parameter out of range");
 omp_set_dynamic(0);omp_set_num_threads(pp);cache.limit=size_t(cap)<<20;
 Tokenizer tok;auto ids=tok.encode(raw.empty()?prompt(question):contents(raw));tok.trim();
 check(limit>=1&&ids.size()>=2&&ids.size()+size_t(limit)<=kv_limit,"need >=2 prompt tokens, at most 65536 prompt + reserved output");
 check(chunk>=16&&chunk<=1024,"chunk outside 16..1024");
 context_cap=ids.size()+limit;
 long long kv_bytes=kv_row_bytes(int8_kv)*context_cap*(10+!!depth);
 if(!kv_dir.empty()){
  struct statvfs st{};
  check(!statvfs(kv_dir.c_str(),&st)&&st.f_bavail*st.f_frsize>size_t(kv_bytes)+(64ull<<20),"insufficient disk for reserved KV");
 }
 long pages=cold?cold_reset():-1;
 double t0=now();Model m(tg);
 unique_ptr<Draft> d;if(depth)d=make_unique<Draft>(m);
 ofstream dump;if(!logitsfile.empty()){dump.open(logitsfile,ios::binary);check(bool(dump),"cannot open logits file");}
 IDs output;Trace tr;int offered=0,hits=0;
 auto emit=[&](const Vec& logits,int row){
  int id=max_id(logits,row);output.push_back(id);
#ifdef LAMQ_EVENTS
  if(!quiet){
   const auto& bytes=tok.words.at(id);
   static const char alphabet[]="0123456789abcdef";
   string hex;hex.reserve(bytes.size()*2);
   for(unsigned char ch:bytes){hex+=alphabet[ch>>4];hex+=alphabet[ch&15];}
   cout<<output.size()<<" "<<id<<" "<<rss()<<" "<<hex<<'\n'<<flush;
  }
#else
  if(!quiet)cout<<tok.words.at(id)<<flush;
#endif
  if(!logitsfile.empty()){dump.write((const char*)(logits.data()+row*VOC),VOC*4);check(bool(dump),"cannot save logits");}
  return id;
 };
 long preio=io_blocks();double begin=now(),init=0;Vec first;
 vector<double> times;IDs ends;int length=ids.size();
 for(int lo=0;lo<length;){
  int hi=min(lo+chunk,length);
  if(length-hi==1)--hi; // avoid a one-row prompt tile
  first=m.forward(IDs(ids.begin()+lo,ids.begin()+hi),false,hi==length);
  double sync0=now();
  // A hidden row at position i is paired with the token at i+1, even
  // when the next token is the first row of the next prompt tile.
  if(depth)d->sync(IDs(ids.begin()+lo+1,ids.begin()+min(hi+1,length)),m.hidden.data());
  init+=now()-sync0;
  ends.push_back(hi);times.push_back(now()-begin);
  if(length>chunk)cerr<<"progress "<<hi<<"/"<<length<<" elapsed "<<times.back()<<" pp "<<hi/times.back()<<" rss "<<rss()/1048576.<<" QSA "<<qsa_time<<" SDPA "<<attention_time<<endl;
  lo=hi;
 }
 const double pp_qsa=qsa_time,pp_sdpa=attention_time,pp_write=cache_write_s;
 const auto pp_sparse=sparse_queries;
 int pending=emit(first,0);double start=now();
 const auto prm=met;
 double pp_mib=(io_blocks()-preio)/2048.;
 long pprss=rss(),io0=io_blocks();met.reset();tiled=true;
 while(int(output.size())<limit&&!is_end(pending)){
  int remaining=limit-int(output.size());
  int budget=min(depth,remaining-1);
  IDs inputs={pending};double a=now();
  int base=depth?d->pos:0;
  if(budget){
   check(base+1==m.pos,"MTP/target cache offset");
   pool_start(tg);
   Vec h(m.hidden.end()-8192,m.hidden.end());
   for(int j=0;j<budget;j++){
    int proposal=d->predict(inputs.back(),h);inputs.push_back(proposal);
    tr.chosen.push_back(proposal);
    if(is_end(proposal))break;
   }
  }
  double b=now();
  Vec z=m.forward(inputs,inputs.size()>1);
  int n=inputs.size()-1,count=0;
  for(int j=0;j<=n;j++){
   int stock=emit(z,j);pending=stock;
   if(j==n||stock!=inputs[j+1])break;
   count++;if(is_end(stock))break;
  }
  double c=now();
  if(n){
   int keep=count+1;
   m.commit(inputs,keep);
   d->truncate(base+1);
   if(count&&int(output.size())<limit&&!is_end(pending))
    d->sync(IDs(inputs.begin()+1,inputs.begin()+keep),m.hidden.data());
  }
  double end=now();offered+=n;hits+=count;
  tr.proposed.push_back(n);tr.accepted.push_back(count);tr.seconds.push_back(end-a);
  tr.draft+=b-a;tr.verify+=c-b;tr.commit+=end-c;
 }
 double finish=now();
 long peak=rss(),io1=io_blocks();pool_stop();tiled=false;
 cerr<<fixed<<setprecision(5)<<"PP "<<ids.size()<<" "<<ids.size()/(start-begin)<<" s "<<start-begin<<" io "<<prm.access<<" GU "<<prm.gu<<" DN "<<prm.dn<<" att "<<prm.attention<<" recurrent "<<prm.recurrent<<" moe "<<prm.moe<<" shared "<<prm.shared<<" lut "<<prm.lookup<<" head "<<prm.head<<" init "<<init<<" readMiB "<<pp_mib<<" RSS "<<pprss/1048576.<<endl;
 if(!quiet)cout<<'\n';
 double pp_tps=ids.size()/(start-begin);
 double tg_tps=output.size()>1?(output.size()-1)/(finish-start):0;
 cerr<<fixed<<setprecision(4)<<"depth "<<depth<<" input "<<ids.size()<<" decoded "<<output.size()-1<<" pp "<<pp_tps<<" tg "<<tg_tps<<" peak_GiB "<<peak/1048576.<<" accepted "<<hits<<'/'<<offered<<" verify "<<tr.proposed.size()<<" cold_bytes "<<pages<<" draft_s "<<tr.draft<<" verify_s "<<tr.verify<<" commit_s "<<tr.commit<<"\n";
 cerr<<"kernel gu/dn "<<met.gu<<" "<<met.dn<<" attention "<<met.attention<<" delta "<<met.recurrent<<" moe "<<met.moe<<" shared "<<met.shared<<" lookup "<<met.lookup<<" head "<<met.head<<"\n";
 for(int k=2;k<=4;k++){cerr<<"rtr"<<k;for(int t=1;t<=4;t++)cerr<<" "<<met.groups[k][t];cerr<<"\n";}
 if(!stats.empty()){
  int groups=0,singletons=0,big=0;
  for(int v:prm.ppf){groups+=v>0;singletons+=v==1;if(v>10)big+=v;}
  ofstream f(stats);check(bool(f),"cannot write stats");
  f<<setprecision(12)<<"{\"depth\":"<<depth<<",\"cache_mib\":"<<cap<<",\"cached_bytes\":"<<pages<<",\"pp_threads\":"<<pp<<",\"tg_threads\":"<<tg
   <<",\"pin\":"<<(env("PIN","0")=="1"?1:0)<<",\"reserve\":"<<(env("RESERVE","1")=="1"?1:0)
   <<",\"early_drop\":"<<int(early_drop)<<",\"async_hints\":"<<int(stage.async_hints)
   <<",\"hybrid\":"<<(env("HYBRID","1")!="0")<<",\"flex\":"<<(env("FLEX","1")!="0")
   <<",\"io_threads\":"<<stage.team.size()<<",\"load_s\":"<<begin-t0<<",\"ttft_s\":"<<start-begin<<",\"mtp_prefill_s\":"<<init<<",\"decode_s\":"<<finish-start
   <<",\"kv_format\":\""<<(int8_kv?"int8":"fp32")<<"\",\"pp_write_s\":"<<pp_write<<",\"tg_write_s\":"<<cache_write_s-pp_write<<",\"tg_qsa_s\":"<<qsa_time-pp_qsa<<",\"tg_sdpa_s\":"<<attention_time-pp_sdpa
   <<",\"chunk\":"<<chunk<<",\"kv_file\":"<<int(!kv_dir.empty())<<",\"kv_reserved\":"<<kv_bytes<<",\"pp_qsa_s\":"<<pp_qsa<<",\"pp_sdpa_s\":"<<pp_sdpa<<",\"pp_sparse\":"<<pp_sparse
   <<",\"chunk_ends\":";printlist(f,ends);f<<",\"chunk_elapsed\":";printlist(f,times);f
   <<",\"pp_groups\":"<<groups<<",\"pp_singletons\":"<<singletons<<",\"pp_popular_routes\":"<<big
   <<",\"pp_read_mib\":"<<pp_mib<<",\"pp_access\":"<<prm.access<<",\"pp_gu\":"<<prm.gu<<",\"pp_dn\":"<<prm.dn<<",\"pp_att\":"<<prm.attention<<",\"pp_gdn\":"<<prm.recurrent<<",\"pp_moe\":"<<prm.moe<<",\"pp_shared\":"<<prm.shared<<",\"pp_lut\":"<<prm.lookup<<",\"pp_head\":"<<prm.head
   <<",\"pp\":"<<pp_tps<<",\"tg\":"<<tg_tps<<",\"peak\":"<<peak/1048576.<<",\"pp_peak\":"<<pprss/1048576.
   <<",\"io_mib\":"<<(io1-io0)/2048.<<",\"draft_s\":"<<tr.draft<<",\"verify_s\":"<<tr.verify<<",\"commit_s\":"<<tr.commit
   <<",\"attention_s\":"<<met.attention<<",\"delta_s\":"<<met.recurrent<<",\"moe_s\":"<<met.moe<<",\"shared_s\":"<<met.shared<<",\"lookup_s\":"<<met.lookup<<",\"head_s\":"<<met.head
   <<",\"expert_kernel_s\":"<<met.group<<",\"expert_io_s\":"<<met.access<<",\"accepted\":"<<hits<<",\"offered\":"<<offered
   <<",\"ids\":";printlist(f,ids);f<<",\"tokens\":";printlist(f,output);
  f<<",\"round_offered\":";printlist(f,tr.proposed);f<<",\"round_accepted\":";printlist(f,tr.accepted);
  f<<",\"draft_ids\":";printlist(f,tr.chosen);f<<",\"round_s\":";printlist(f,tr.seconds);f<<"}\n";
 }
 return 0;
}catch(const exception&e){pool_stop();cerr<<"Error: "<<e.what()<<'\n';return 1;}
