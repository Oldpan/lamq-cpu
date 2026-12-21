// Convert previously generated token IDs back to bytes. No model inference.
#include "token.hpp"
int main(int argc,char**argv) try{
 check(argc>1,"usage: v11/text file.json [file2.json ...]");
 Tokenizer tok;tok.trim();
 for(int k=1;k<argc;k++){
  Object log(argv[k]);
  auto print=[&](J values){
   for(int i=0;i<values.size();i++)cout<<tok.words.at(values.at(i).val());
   cout<<"\n";
  };
  cout<<"---- "<<argv[k]<<" ----\n";
  print(log["ids"]);print(log["tokens"]);cout<<"\n";
 }
 return 0;
}catch(const exception& e){cerr<<e.what()<<"\n";return 1;}
