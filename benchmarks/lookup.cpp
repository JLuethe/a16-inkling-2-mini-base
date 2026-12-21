// Replay suffix proposals on each independent archived generation.
#include "llama.h"
#include <algorithm>
#include <iostream>
#include <fstream>
#include <iterator>
#include <vector>
int main(int argc,char **argv) {
    if(argc<3) return 2;
    llama_backend_init();
    auto params=llama_model_default_params();
    params.vocab_only=true;
    auto model=llama_model_load_from_file(argv[1],params);
    if(!model) return 3;
    auto v=llama_model_get_vocab(model);
    std::cout<<"suffix,records,tokens,proposals,accepted,passes\n";
    for(int width:{2,3,4,5}) {
        int records=0,total=0,proposed=0,accepted=0,passes=0;
        for(int i=2;i<argc;i++) {
            std::ifstream file(argv[i]);
            if(!file) return 4;
            std::string s{std::istreambuf_iterator<char>(file),{}};
            std::vector<llama_token> t(s.size()+16);
            int n=llama_tokenize(v,s.data(),s.size(),t.data(),t.size(),false,false);
            if(n<0) return 5;
            if(n<64) continue;
            records++;
            total+=n;
            for(int k=0;k<n;) {
                int a=0;
                for(int j=k-1;j>=width;j--) {
                    if(!std::equal(t.begin()+k-width,t.begin()+k,t.begin()+j-width)) continue;
                    int limit=std::min({4,k-j,n-k});
                    proposed+=limit;
                    while(a<limit && t[j+a]==t[k+a]) a++;
                    break;
                }
                accepted+=a;
                passes++;
                k+=a+1;
            }
        }
        if(!records) return 6;
        std::cout<<width<<','<<records<<','<<total<<','<<proposed<<','<<accepted<<','<<passes<<'\n';
    }
    llama_model_free(model);
    llama_backend_free();
}
