#pragma once
// Compile-time instrumentation. The fast worker has no per-launch timers.
// Durations in seconds. The producer tail overlaps kernels, and is not idle
// CPU time. OS read counters exclude hits in the kernel page cache.
extern "C" void pool_counters(double* stats);
struct Costs {
 double gu=met.gu,dn=met.dn,io=met.access,shared=met.shared,moe=met.moe,
        mix=met.attention,gdn=met.recurrent,lookup=met.lookup,head=met.head;
 void add(const Costs& start){
  const Costs end;
#define ADD(k) k+=end.k-start.k
  ADD(gu);ADD(dn);ADD(io);ADD(shared);ADD(moe);ADD(mix);ADD(gdn);ADD(lookup);ADD(head);
#undef ADD
 }
 void write(){
  cerr<<"{\"gu\":"<<gu<<",\"down\":"<<dn<<",\"access\":"<<io<<",\"shared\":"<<shared
      <<",\"moe_other\":"<<moe-gu-dn-io-shared<<",\"attn_hc\":"<<mix-gdn
      <<",\"gdn\":"<<gdn<<",\"lookup\":"<<lookup<<",\"head\":"<<head<<"}";
 }
};
struct Resources {
 rusage last{};
 Resources(){getrusage(RUSAGE_SELF,&last);}
 void write(){
  auto seconds=[](timeval v){return v.tv_sec+v.tv_usec*1e-6;};
  rusage r;getrusage(RUSAGE_SELF,&r);
  cerr<<"{\"user\":"<<seconds(r.ru_utime)-seconds(last.ru_utime)<<",\"sys\":"<<seconds(r.ru_stime)-seconds(last.ru_stime)
      <<",\"readMiB\":"<<(r.ru_inblock-last.ru_inblock)/2048.<<",\"major\":"<<r.ru_majflt-last.ru_majflt
      <<",\"minor\":"<<r.ru_minflt-last.ru_minflt<<",\"peakKiB\":"<<r.ru_maxrss
      <<",\"voluntary\":"<<r.ru_nvcsw-last.ru_nvcsw<<",\"involuntary\":"<<r.ru_nivcsw-last.ru_nivcsw<<"}";
  last=r;
 }
};
struct Profile {
 Resources res;
 Costs main,draft;
 double start=now(),propose=0,verify=0,resync=0;
 int rounds[4]{},accept[4]{},trials[4]{};
 double cost[4]{};
 Profile(){double ignored[3];pool_counters(ignored);}
 void prompt(){
  cerr<<setprecision(8)<<"{\"pp\":";Costs{}.write();cerr<<",\"pp_os\":";res.write();
#ifdef LAMQ_PROFILE
  cerr<<",\"pp_stage\":";io_counts.write();
#endif
  met.reset();
 }
 void record(int k,int ok,double seconds){
  ++rounds[k];cost[k]+=seconds;
  for(int i=1;i<=k;i++){++trials[i];accept[i]+=ok>=i;}
 }
 void report(double ttft,double elapsed,int n,int count){
#ifdef LAMQ_PROFILE
  cerr<<",\"tg_stage\":";io_counts.write();
#endif
  double pool[3];pool_counters(pool);
  cerr<<",\"target\":";main.write();cerr<<",\"draft\":";draft.write();cerr<<",\"tg_os\":";res.write();
  cerr<<",\"input\":"<<n<<",\"output\":"<<count<<",\"ttft\":"<<ttft<<",\"wall\":"<<elapsed
      <<",\"propose\":"<<propose<<",\"verify\":"<<verify<<",\"resync\":"<<resync
      <<",\"pool_calls\":"<<pool[0]<<",\"pool_jobs\":"<<pool[1]<<",\"producer_tail\":"<<pool[2]
      <<",\"depth\":[";
  for(int i=0;i<4;i++)cerr<<(i?",":"")<<"["<<rounds[i]<<","<<cost[i]<<","<<accept[i]<<","<<trials[i]<<"]";
  cerr<<"],\"jobs_2_3_4_by_width\":[";
  for(int k=2;k<=4;k++){cerr<<(k==2?"":",")<<"[";for(int t=1;t<=4;t++)cerr<<(t==1?"":",")<<met.groups[k][t];cerr<<"]";}
  cerr<<"]}"<<endl;
 }
};
