#include <thread>
#include <sched.h>
#include <unistd.h>
#include <vector>
#include <atomic>
#include <cstdlib>
#include <cassert>
// Synchronous, one producer. A ticket holds epoch, count and index.
// No worker reads the stack task unless it has claimed a valid ticket.
// The last completion releases the producer, even if unrelated threads slept.
#ifdef LAMQ_PROFILE
#include <chrono>
static double calls=0,jobs=0,tail=0;
extern "C" void pool_counters(double* p){
 p[0]=calls;p[1]=jobs;p[2]=tail;calls=jobs=tail=0;
}
#endif
namespace work {
struct alignas(128) Tickets {std::atomic<uint64_t> value{0};} issued;
struct alignas(128) Completion {std::atomic<int> left{0};} pending;
struct alignas(128) Task { void (*run)(void*,int); void* data; } current;
static std::atomic<bool> stopping{false};
static std::vector<std::thread> team;
static uint32_t epoch;
static bool active=false;
static bool take(){
 uint64_t w=issued.value.load(std::memory_order_relaxed);
 if(uint16_t(w)>=uint16_t(w>>16))return false;
 w=issued.value.fetch_add(1,std::memory_order_acquire);
 if(uint16_t(w)>=uint16_t(w>>16))return false;
 current.run(current.data,uint16_t(w));
 pending.left.fetch_sub(1,std::memory_order_acq_rel);
 return true;
}
static cpu_set_t saved;
static bool pin=false;
static int ids[CPU_SETSIZE];
static void bind_one(int i){
 cpu_set_t b; CPU_ZERO(&b); CPU_SET(ids[i],&b);
 if(sched_setaffinity(0,sizeof(b),&b)!=0)std::abort();
}
static void worker(int i){
 if(pin)bind_one(i);
 while(!stopping.load(std::memory_order_relaxed)){
  if(!take())_mm_pause();
 }
}
static void stop(){
 stopping.store(true);
 for(auto& t:team)t.join();
 team.clear();active=false;
 if(pin){if(sched_setaffinity(0,sizeof(saved),&saved)!=0)std::abort();pin=false;}
}
template<typename Body> static inline void launch(int count,Body body){
 if(!active){
  #pragma omp parallel for schedule(dynamic,1)
  for(int i=0;i<count;i++)body(i);
  return;
 }
 assert(count>0 && count<60000);
 current.run=[](void* arg,int i){(*static_cast<Body*>(arg))(i);};
 current.data=&body;
 pending.left.store(count,std::memory_order_relaxed);
 issued.value.store((uint64_t(++epoch)<<32)|(uint64_t(count)<<16),std::memory_order_release);
 while(take()){}
#ifdef LAMQ_PROFILE
 auto mark=std::chrono::steady_clock::now();
#endif
 while(pending.left.load(std::memory_order_acquire))_mm_pause();
#ifdef LAMQ_PROFILE
 ++calls;jobs+=count;tail+=std::chrono::duration<double>(std::chrono::steady_clock::now()-mark).count();
#endif
}
}
extern "C" void pool_start(int size){
 if(work::active)return;
 work::stopping.store(false);work::active=true;
 const char* opt=std::getenv("PIN");
 if(opt&&*opt=='1'&&!sched_getaffinity(0,sizeof(work::saved),&work::saved)){
  int cnt=0;for(int i=0;i<CPU_SETSIZE;i++)if(CPU_ISSET(i,&work::saved))work::ids[cnt++]=i;
  work::pin=cnt>=size&&size>1;
 }
 for(int i=1;i<size;i++)work::team.emplace_back(work::worker,i);
 if(work::pin)work::bind_one(0);
}
extern "C" void pool_stop(){work::stop();}
