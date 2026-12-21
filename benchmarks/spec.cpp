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
static IDs propose(const IDs &h,int budget){
    int n=int(h.size());
    for(int width=std::min(6,n-1);width>=2;width--){
        for(int j=n-1;j>=width;j--){
            if(!std::equal(h.end()-width,h.end(),h.begin()+j-width))continue;
            return IDs(h.begin()+j,h.begin()+std::min(n,j+budget));
        }
    }
    return {};
}
int main(int argc,char **argv){
    check(argc==3);
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;mp.use_extra_bufts=false;
    auto model=llama_model_load_from_file(argv[1],mp);
    check(model);
    auto v=llama_model_get_vocab(model);
    int vocab=llama_vocab_n_tokens(v);
    auto cp=llama_context_default_params();
    bool rollback=std::getenv("INK_SNAPSHOTS")!=nullptr;
    if(rollback)cp.n_rs_seq=6;
    cp.n_ctx=384;cp.n_batch=cp.n_ubatch=256;
    cp.n_threads=cp.n_threads_batch=4;
    cp.offload_kqv=cp.op_offload=false;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto ctx=llama_init_from_model(model,cp);
    check(ctx && (!rollback || llama_n_rs_seq(ctx)>=6));
    auto b=llama_batch_ext_init(ctx);
    check(b);
    auto mem=llama_get_memory(ctx);
    auto forward=[&](const IDs &ids,int pos,bool all){
        llama_batch_ext_clear(b);
        for(int j=0;j<(int)ids.size();j++,pos++){
            int idx=llama_batch_ext_add_token(b,0,ids[j]);
            check(idx>=0 && llama_batch_ext_set_pos(b,idx,&pos) && llama_batch_ext_set_output_logits(b,idx,all||j+1==(int)ids.size()));
        }
        check(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b));
        IDs pred;
        for(int i=all?0:int(ids.size())-1;i<(int)ids.size();i++){
            auto scores=llama_get_logits_ith(ctx,i);
            check(scores);
            auto best=std::max_element(scores,scores+vocab);
            check(std::isfinite(*best));pred.push_back(best-scores);
        }
        return pred;
    };
    puts("case,mode,tokens,proposed,accepted,verifier_calls,rebuilds,seconds,tok_s,exact");
    std::ifstream file(argv[2]);check(file.good());
    int id=0;
    for(std::string line;std::getline(file,line);id++){
        IDs input(128);
        int n=llama_tokenize(v,line.data(),line.size(),input.data(),128,true,false);
        check(n>1 && n<=128);
        input.resize(n);
        IDs reference;
        for(int mode:{0,1,2}){
            llama_memory_clear(mem,true);
            IDs history=input;
            int token=forward(input,0,false).back();
            int depth=mode==1?4:2,proposed=0,accepted=0,calls=0,rebuilds=0;
            auto start=Clock::now();
            while(history.size()<input.size()+64 && !llama_vocab_is_eog(v,token)){
                int pos=history.size();
                history.push_back(token);
                int left=int(input.size()+64-history.size());
                if(!left) break;
                IDs draft=mode?propose(history,std::min(depth,left)):IDs{};
                auto eog=std::find_if(draft.begin(),draft.end(),[&](int t){return llama_vocab_is_eog(v,t);});
                draft.erase(eog,draft.end());
                IDs batch={token};
                batch.insert(batch.end(),draft.begin(),draft.end());
                auto answers=forward(batch,pos,true);
                calls++;
                size_t good=0;
                while(good<draft.size() && answers[good]==draft[good])good++;
                history.insert(history.end(),draft.begin(),draft.begin()+good);
                token=answers[good];
                proposed+=draft.size();accepted+=good;
                if(good<draft.size() && !llama_memory_seq_rm(mem,0,history.size(),-1)){
                    llama_memory_clear(mem,true);
                    token=forward(history,0,false).back();rebuilds++;
                }
                if(mode==2 && !draft.empty())depth=std::clamp(depth+(good==draft.size()?1:-1),1,6);
            }
            double sec=std::chrono::duration<double>(Clock::now()-start).count();
            if(!mode)reference=history;
            int tokens=history.size()-input.size();
            printf("%d,%d,%d,%d,%d,%d,%d,%.6f,%.4f,%d\n",id,mode,tokens,proposed,accepted,calls,rebuilds,sec,tokens/sec,reference==history);
            fflush(stdout);
            check(reference==history);
        }
    }
    llama_batch_ext_free(b);llama_free(ctx);llama_model_free(model);llama_backend_free();
}
