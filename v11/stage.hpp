#pragma once
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
// Map only the current round's cold experts. The preceding layer has finished
// all GU/DN work when its mapping is released. Wait before touching cold data.
struct Stage {
 int readers=2;
 vector<thread> team;
 mutex lock;condition_variable start,done;
 int epoch=0,count=0,active=0,fd=-1;
 atomic<int> next{0};atomic<bool> failed{false};
 array<const Expert*,256> selected{};
 Mapping* release=nullptr;
 bool stopping=false;
 bool async_hints=env("ASYNC_HINTS","0")=="1";
 cpu_set_t initial{};
 Stage(){CPU_ZERO(&initial);sched_getaffinity(0,sizeof(initial),&initial);}
 void loop(){
  if(env("PIN","0")=="1" && CPU_COUNT(&initial)>1){
   auto chosen=initial;
   if(env("RESERVE","1")=="1"){
    for(int i=CPU_SETSIZE-1;i>=0;i--)if(CPU_ISSET(i,&initial)){
     CPU_ZERO(&chosen);CPU_SET(i,&chosen);break;
    }
   }
   sched_setaffinity(0,sizeof(chosen),&chosen);
  }
  int seen=0;
  for(;;){
   unique_lock<mutex> l(lock);
   start.wait(l,[&]{return stopping||epoch!=seen;});
   if(stopping)return;
   seen=epoch;l.unlock();
   // Issue read-ahead on both readers first. A reader can start mapping
   // as soon as all hints have been claimed; populate also works without a hint.
   const int hints=async_hints?count:0;
   for(int i=next.fetch_add(1);i<count+hints+1;i=next.fetch_add(1)){
    if(i<hints){
     auto& e=*selected[i];
     posix_fadvise(fd,e.off,e.length,POSIX_FADV_WILLNEED);
    }else if(i==hints){
     if(release&&madvise((void*)release->p,release->size,MADV_DONTNEED))failed=true;
    }else{
     auto& e=*selected[i-hints-1];
     if(madvise((void*)e.gu,e.length,MADV_POPULATE_READ))failed=true;
    }
   }
   l.lock();if(!--active)done.notify_one();
  }
 }
 void launch(int f,const Expert* tab,const IDs& wanted,Mapping* previous){
  if(team.empty()){
   readers=stoi(env("READERS","2"));check(readers>=1&&readers<=8,"readers");
   for(int i=0;i<readers;i++)team.emplace_back([this]{loop();});
  }
  fd=f;count=wanted.size();release=previous;
  for(int i=0;i<count;i++){
   const auto& e=tab[wanted[i]];selected[i]=&e;
   if(!async_hints)posix_fadvise(f,e.off,e.length,POSIX_FADV_WILLNEED);
  }
  {lock_guard<mutex> l(lock);next=0;active=team.size();++epoch;}
  start.notify_all();
 }
 void wait(){
  unique_lock<mutex> l(lock);done.wait(l,[&]{return active==0;});
  check(!failed,"unable to map or release expert");
 }
 void stop(){
  {lock_guard<mutex> l(lock);stopping=true;}
  start.notify_all();for(auto& x:team)x.join();team.clear();
 }
 ~Stage(){stop();}
};
inline Stage stage;
inline bool staged=env("STAGE","1")=="1";
