// Exact greedy suffix proposals. Confirm every draft token with the target.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
using IDs=std::vector<llama_token>;
using Clock=std::chrono::steady_clock;
static void check(bool ok){if(!ok)std::abort();}
#include "propose.h"
int main(int argc,char **argv) {
    check(argc==3);
    llama_backend_init();
    auto p=llama_model_default_params();
    p.vocab_only=true;
    p.n_gpu_layers=0;
    auto m=llama_model_load_from_file(argv[1],p);
    check(m);
    auto v=llama_model_get_vocab(m);
    std::ifstream file(argv[2]);
    check(file.good());
    puts("domain,depth,tokens,calls,proposed,accepted,rejections");
    for(std::string line;std::getline(file,line);){
        auto pos=line.find('|');
        check(pos!=std::string::npos);
        auto domain=line.substr(0,pos),text=line.substr(pos+1);
        while((pos=text.find("\\n"))!=std::string::npos)text.replace(pos,2,"\n");
        IDs ids(512);
        int n=llama_tokenize(v,text.data(),text.size(),ids.data(),ids.size(),true,false);
        check(n>8 && n<=512);
        for(int depth=1;depth<=6;depth++){
            int calls=0,issued=0,good=0,rejected=0;
            IDs h(ids.begin(),ids.begin()+8);
            while(int(h.size())<n){
                h.push_back(ids[h.size()]);
                auto draft=propose(h,std::min(depth,n-int(h.size())));
                calls++;
                issued+=draft.size();
                for(auto t:draft){
                    if(t!=ids[h.size()]){rejected++;break;}
                    h.push_back(t);
                    good++;
                }
            }
            check(calls+good==n-8);
            printf("%s,%d,%d,%d,%d,%d,%d\n",domain.c_str(),depth,n-8,calls,issued,good,rejected);
        }
    }
    llama_model_free(m);
    llama_backend_free();
    return 0;
}
