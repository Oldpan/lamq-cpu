#pragma once
#include "base.hpp"
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
struct Tokenizer{
 unordered_map<string,int> vocab;
 unordered_map<u64,pair<int,int>> ranks;
 array<int,256> byte_ids{};
 vector<pair<string,int>> added;
 vector<string> words;
 pcre2_code* re=nullptr;
 static u64 key(int a,int b){return (u64(a)<<32)|uint32_t(b);}
 Tokenizer():words(248320){
  Object j(root+"tokenizer.json");auto m=j["model"];
  string pat=j["pre_tokenizer"]["pretokenizers"].at(0)["pattern"]["Regex"].str();int err;PCRE2_SIZE pos;
  re=pcre2_compile((PCRE2_SPTR)pat.data(),pat.size(),PCRE2_UTF|PCRE2_UCP,&err,&pos,nullptr);
  check(re,"PCRE2");int next=256;unordered_map<int,int> from;
  for(int b=0;b<256;b++)from[(b>=33&&b<=126)||(b>=161&&b<=172)||b>=174?b:next++]=b;
  auto raw=[&](const string&s){string out;for(size_t i=0;i<s.size();){
    int ch=(Byte)s[i++];if(ch>=128){check(ch<224 && i<s.size(),"byte alphabet");ch=((ch&31)<<6)|((Byte)s[i++]&63);}out+=char(from.at(ch));}return out;};
  vocab.reserve(260000);
  m["vocab"].each([&](string k,J v){int id=v.val();words.at(id)=raw(k);vocab[words[id]]=id;});
  for(int b=0;b<256;b++)byte_ids[b]=vocab.at(string(1,char(b)));
  auto merges=m["merges"];ranks.reserve(merges.size());
  for(int i=0;i<merges.size();i++){
   auto s=merges.at(i).str();auto p=s.find(' ');check(p!=string::npos,"merges");
   string a=raw(s.substr(0,p)),b=raw(s.substr(p+1));
   ranks[key(vocab.at(a),vocab.at(b))]={i,vocab.at(a+b)};
  }
  auto a=j["added_tokens"];for(int i=0;i<a.size();i++){
   J v=a.at(i);int id=v["id"].val();string s=v["content"].str();added.emplace_back(s,id);
   if(!v["special"].val())words.at(id)=s;
  }
 }
 void piece(const string& text,IDs& out)const{
  if(text.empty())return;
  auto it=vocab.find(text);if(it!=vocab.end()){out.push_back(it->second);return;}
  IDs a;for(Byte b:text)a.push_back(byte_ids[b]);
  for(;;){
   int rank=INT32_MAX,pos=-1,merged=-1;for(int i=0;i+1<int(a.size());i++){
    auto q=ranks.find(key(a[i],a[i+1]));if(q!=ranks.end()&&q->second.first<rank){
     rank=q->second.first;merged=q->second.second;pos=i;
    }
   }
   if(pos<0)break;
   a[pos]=merged;a.erase(a.begin()+pos+1);
  }
  out.insert(out.end(),a.begin(),a.end());
 }
 void normal(string s,IDs& out)const{
  if(s.empty())return;
  auto*md=pcre2_match_data_create_from_pattern(re,nullptr);
  size_t p=0;
  while(p<s.size()){
   int r=pcre2_match(re,(PCRE2_SPTR)s.data(),s.size(),p,0,md,nullptr);
   if(r==PCRE2_ERROR_NOMATCH){piece(s.substr(p),out);break;}
   check(r>0,"invalid input");auto a=pcre2_get_ovector_pointer(md);check(a[1]>p,"empty match");
   if(a[0]>p)piece(s.substr(p,a[0]-p),out);
   piece(s.substr(a[0],a[1]-a[0]),out);p=a[1];
  }
  pcre2_match_data_free(md);
 }
 IDs encode(const string&s)const{
  check(s.size()<=64ull*1024*1024,"input too large");size_t p=0;IDs out;
  while(p<s.size()){
   size_t end=s.size(),size=0;int id=-1;
   for(auto& e:added){auto i=s.find(e.first,p);if(i<end||(i==end && e.first.size()>size)){id=e.second;end=i;size=e.first.size();}}
   normal(s.substr(p,end-p),out);if(id>=0)out.push_back(id);p=end+size;
  }
  return out;
 }
 void trim(){decltype(vocab)().swap(vocab);decltype(ranks)().swap(ranks);malloc_trim(0);}
 ~Tokenizer(){pcre2_code_free(re);}
};
string prompt(string question){
 return "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"+question+"<|im_end|>\n<|im_start|>assistant\n<think></think>";
}
