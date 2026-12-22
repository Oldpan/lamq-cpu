#pragma once
// Draft-only vocabulary pruning. A draft is only a guess. Model::forward
// still computes every target logit and choose() makes every emission.
// Keep the small Stock buckets (including special tokens), plus a contiguous
// CJK range in the sorted large bucket. Fall back for any other packing.
struct ProposalRows {
 vector<pair<const int*,Linear>> parts;
 explicit ProposalRows(const Model& model){
  if(env("V16_DRAFT","short")=="full"||model.out.size()!=12)return;
  auto& [keys,lin]=model.out[10];
  if(lin.k!=5||lin.m!=65536||!is_sorted(keys,keys+lin.m))return;
  int lo=lower_bound(keys,keys+lin.m,94000)-keys;
  int hi=lower_bound(keys,keys+lin.m,118000)-keys;
  if(hi<=lo)return;
  parts.assign(model.out.begin(),model.out.begin()+9);
  Linear slice=lin;slice.m=hi-lo;slice.code+=size_t(lo)*lin.n*lin.k/8;slice.scale+=lo;
  parts.emplace_back(keys+lo,slice);
 }
 int best(const Model& model,const Vec& y)const{
  if(parts.empty())return max_id(model.project(y));
  int id=-1;float best=-INFINITY;
  for(auto& [keys,lin]:parts){
   auto r=lin(y);
   for(int i=0;i<lin.m;i++)if(r[i]>best||(r[i]==best&&keys[i]<id)){
    best=r[i];id=keys[i];
   }
  }
  check(id>=0&&isfinite(best),"empty draft projection");return id;
 }
};
