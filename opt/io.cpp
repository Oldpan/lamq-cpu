#include <unistd.h>
#include <cstdint>
#include <errno.h>
#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
extern "C" int issue(int fd, const int64_t *req, int count, unsigned char *buf,int async){
 int fail=0;
 if(async) for(int i=0; i<count; i++) posix_fadvise(fd,req[i*3],req[i*3+1],POSIX_FADV_WILLNEED);
 #pragma omp parallel for schedule(dynamic,1) reduction(+:fail)
 for(int i=0;i<count;i++){
  int64_t off=req[i*3], n=req[i*3+1], where=req[i*3+2];
  if(buf==nullptr){
   void *p=(void*)(uintptr_t)where;
   if(madvise(p,n,MADV_POPULATE_READ)!=0) fail+=1;
   continue;
  }
  int64_t r=0;
  while(r<n){
   auto x=pread(fd,buf+where+r,n-r,off+r);
   if(x<0 && errno==EINTR)continue;
   if(x<=0){fail++;break;}
   r+=x;
  }
 }
 return fail;
}
