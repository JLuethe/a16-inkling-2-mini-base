// Vocabulary-only replay. No weight loading or llama context.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
using IDs=std::vector<llama_token>;
using Clock=std::chrono::steady_clock;
static void check(bool ok){if(!ok)std::abort();}
#include "propose.h"
struct Call {IDs h;int depth;};
int main(int argc,char **argv) {
    check(argc==4);
    llama_backend_init();
    auto p=llama_model_default_params();
    p.vocab_only=true;
    p.n_gpu_layers=0;
    auto m=llama_model_load_from_file(argv[1],p);
    check(m);
    auto v=llama_model_get_vocab(m);
    std::ifstream prompts(argv[2]),responses(argv[3]);
    check(prompts.good() && responses.good());
    puts("case,depth,calls,offered,accepted,rejected,median_ns,min_ns,max_ns");
    int id=0;
    for(std::string line,output;std::getline(prompts,line);++id){
        IDs input(128),target;
        int n=llama_tokenize(v,line.data(),line.size(),input.data(),128,true,false);
        check(n>1 && n<=128);
        input.resize(n);
        check(bool(std::getline(responses,output)));
        std::istringstream stream(output);
        for(int token;stream>>token;){
            check(token>=0 && token<llama_vocab_n_tokens(v));
            if(llama_vocab_is_eog(v,token)) break;
            target.push_back(token);
        }
        check(!target.empty() && target.size()<=64);
        for(int mode=0;mode<=6;++mode){
            int depth=mode?mode:2;
            IDs h=input;
            int offered=0,accepted=0,rejected=0;
            std::vector<Call> calls;
            for(size_t i=0;i<target.size();){
                h.push_back(target[i++]);
                int left=64-int(i);
                if(!left) break;
                int budget=std::min(left,depth);
                calls.push_back({h,budget});
                auto draft=propose(h,budget);
                draft.erase(std::find_if(draft.begin(),draft.end(),[&](int t){return llama_vocab_is_eog(v,t);}),draft.end());
                offered+=int(draft.size());
                int good=0;
                for(int t:draft){
                    if(i==target.size() || t!=target[i])break;
                    h.push_back(target[i++]);
                    ++good;
                }
                accepted+=good;
                bool partial=good<int(draft.size());
                rejected+=partial;
                if(!mode && !draft.empty())depth=std::clamp(depth+(partial?-1:1),1,6);
            }
            check(!calls.empty());
            double samples[7];
            constexpr int rounds=512;
            for(int trial=-1;trial<7;++trial){
                int total=0;
                auto t0=Clock::now();
                for(int rep=0;rep<rounds;++rep)for(const auto &c:calls){
                    auto draft=propose(c.h,c.depth);
                    draft.erase(std::find_if(draft.begin(),draft.end(),[&](int t){return llama_vocab_is_eog(v,t);}),draft.end());
                    total+=int(draft.size());
                }
                auto elapsed=std::chrono::duration<double,std::nano>(Clock::now()-t0).count();
                check(total==offered*rounds);
                if(trial>=0)samples[trial]=elapsed/(rounds*calls.size());
            }
            std::sort(samples,samples+7);
            printf("%d,%d,%zu,%d,%d,%d,%.3f,%.3f,%.3f\n",id,mode,calls.size(),offered,accepted,rejected,samples[3],samples[0],samples[6]);
        }
    }
    check(id==4);
    llama_model_free(m);
    llama_backend_free();
}
