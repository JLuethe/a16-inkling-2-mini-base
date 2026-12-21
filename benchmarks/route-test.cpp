#include "llama.h"
#include <cstdio>
#include <fstream>
#include <string>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include <chrono>
static void check(bool ok){ if(!ok) std::abort(); }
int main(int argc,char **argv){
    check(argc==2 || argc==4);
    const int steps=argc==4?std::atoi(argv[3]):32;
    check(steps>0 && steps<=512);
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;mp.use_extra_bufts=false;
    auto model=llama_model_load_from_file(argv[1],mp);
    check(model);
    auto v=llama_model_get_vocab(model);
    const int vocab=llama_vocab_n_tokens(v);
    check(vocab==200058);
    auto cp=llama_context_default_params();
    cp.n_ctx=steps+256;cp.n_batch=cp.n_ubatch=128;
    int threads=std::getenv("INK_THREADS")?std::atoi(std::getenv("INK_THREADS")):4;
    check(threads==2 || threads==4 || threads==6 || threads==8 || threads==12);
    cp.n_threads=cp.n_threads_batch=threads;
    cp.offload_kqv=cp.op_offload=false;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto ctx=llama_init_from_model(model,cp);
    check(ctx);
    auto b=llama_batch_ext_init(ctx);
    check(b);
    std::vector<std::string> prompts={"At the end of each day, the librarian carefully checks the books. First,",
        "The following Python function returns the sum of the even numbers in a list.\n\ndef even_sum(values):\n    "};
    if(argc==4){
        std::ifstream input(argv[2]);check(input.good());
        prompts.clear();
        for(std::string line;std::getline(input,line);)if(!line.empty())prompts.push_back(line);
        check(!prompts.empty());
    }
    puts("case,round,route,tokens,tok_s,changed_logits,max_abs");
    for(size_t example=0;example<prompts.size();example++){
        const char *text=prompts[example].c_str();
        llama_token ids[128];
        int n=llama_tokenize(v,text,strlen(text),ids,128,true,false);
        check(n>1 && n<128);
        std::vector<float> reference;
        reference.reserve((steps+1)*size_t(vocab));
        std::vector<int> tokens;
        for(int r=0;r<(argc==4?2:5);r++){
            bool route=(r==1||r==4);
            if(route) setenv("INKLING_ROUTE","1",1);
            else unsetenv("INKLING_ROUTE");
            llama_memory_clear(llama_get_memory(ctx),true);
            llama_pos pos=0;
            int token=-1,changes=0;
            float peak=0;
            double secs=0;
            int first_end=-1;
            for(int i=0;i<=steps;i++){
                llama_batch_ext_clear(b);
                const int count=i?1:n;
                for(int j=0;j<count;j++,pos++){
                    int idx=llama_batch_ext_add_token(b,0,i?token:ids[j]);
                    check(idx>=0 && llama_batch_ext_set_pos(b,idx,&pos) && llama_batch_ext_set_output_logits(b,idx,j+1==count));
                }
                auto start=std::chrono::steady_clock::now();
                check(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b));
                auto scores=llama_get_logits_ith(ctx,count-1);
                check(scores);
                token=std::max_element(scores,scores+vocab)-scores;
                if(i) secs+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
                if(first_end<0 && llama_vocab_is_eog(v,token))first_end=i;
                if(!r){
                    reference.insert(reference.end(),scores,scores+vocab);
                    tokens.push_back(token);
                }
                for(int k=0;k<vocab;k++){
                    float delta=std::abs(reference[i*vocab+k]-scores[k]);
                    check(std::isfinite(delta));
                    peak=std::max(peak,delta);
                    changes+=delta!=0;
                }
                check(tokens[i]==token);
            }
            printf("%zu,%d,%d,%d,%.5f,%d,%.9g\n",example,r,route,steps,steps/secs,changes,peak);
            fprintf(stderr,"end %zu %d %d\n",example,r,first_end);
            fflush(stdout);
            check(!changes);
        }
    }
    llama_batch_ext_free(b);llama_free(ctx);llama_model_free(model);llama_backend_free();
}
