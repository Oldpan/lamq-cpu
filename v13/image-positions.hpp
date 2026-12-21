#pragma once
// At most one still image per request. All offsets are in model tokens.
// A text-only prefix ending before the image remains reusable.
struct Frame {
 static constexpr int pad=248056;
 int begin=-1,h=0,w=0;
 Vec pixels;
 bool bind(const IDs& ids){
  int n=count(ids.begin(),ids.end(),pad);
  if(!n)return h==0&&w==0;
  if(h*w!=n||pixels.size()!=size_t(n)*2048)return false;
  begin=find(ids.begin(),ids.end(),pad)-ids.begin();
  if(begin==0||begin+n>=int(ids.size())||ids[begin-1]!=248053||ids[begin+n]!=248054)return false;
  return count(ids.begin()+begin,ids.begin()+begin+n,pad)==n;
 }
 bool within(int i)const{return begin>=0&&i>=begin&&i<begin+w*h;}
 int rope(int absolute,int channel)const{
  if(begin<0||absolute<begin)return absolute;
  int relative=absolute-begin;
  if(relative>=h*w)return absolute+max(h,w)-h*w;
  if(channel%3==1)return begin+relative/w;
  if(channel%3==2&&channel<30)return begin+relative%w;
  return begin;
 }
 const float* embedding(int index)const{return pixels.data()+size_t(index-begin)*2048;}
 bool same(const Frame& b)const{
  return begin==b.begin&&h==b.h&&w==b.w&&pixels.size()==b.pixels.size()&&
         (pixels.empty()||!memcmp(pixels.data(),b.pixels.data(),pixels.size()*4));
 }
};
