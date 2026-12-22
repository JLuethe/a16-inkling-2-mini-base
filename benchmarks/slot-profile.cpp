#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "affinity-plan.h"
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#include "slot-counters.h"
using Slots=std::array<int32_t,8>;
int main(int argc,char **argv){
    assert(argc==4);
    const int policy=std::stoi(argv[2]);
    bool verify=std::string(argv[3])=="check";
    auto be=ggml_backend_cpu_init();
    auto params=ggml_threadpool_params_default(4);
    params.strict_cpu=true;
    for(int cpu:{0,1,6,7})params.cpumask[cpu]=true;
    auto pool=ggml_threadpool_new(&params);
    assert(pool);
    ggml_backend_cpu_set_n_threads(be,4);
    ggml_backend_cpu_set_threadpool(be,pool);
    std::ifstream f(argv[1]);
    int pos;
    std::string name;
    std::vector<Slots> route;
    while(f>>name>>pos && name=="ffn_moe_topk-0"){
        assert(pos==int(route.size()));
        Slots ids{};
        for(auto &id:ids)assert(f>>id);
        route.push_back(ids);
    }
    assert(route.size()>100);
    constexpr int m=512,k=256,n=128;
    auto ctx=ggml_init({1<<20,nullptr,true});
    const auto type=getenv("SLOT_Q40")?GGML_TYPE_Q4_0:GGML_TYPE_Q4_K;
    auto w=ggml_new_tensor_3d(ctx,type,k,m,n);
    auto ids=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,8);
    auto plan=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,8);
    auto hint=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,1);
    auto graph=ggml_new_graph_custom(ctx,32,false);
    auto x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,k,8,1);
    auto y=ggml_mul_mat_id(ctx,w,x,ids);
    y->src[4]=plan;
    y->src[5]=hint;
    ggml_build_forward_expand(graph,y);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,be);
    assert(buf);
    std::vector<unsigned char> packed(ggml_nbytes(w));
    std::mt19937 rng(561);
    // Repeat a quantized group of eight synthetic experts across the arena.
    std::vector<float> raw(k*m*8);
    for(auto &a:raw)a=(int(rng()%500)-250)/200.f;
    for(int i=0;i<16;i++){
        size_t chunk=packed.size()/16;
        assert(ggml_quantize_chunk(type,raw.data(),packed.data()+chunk*i,0,m*8,k,nullptr)==chunk);
        raw[i+1]*=-1;
    }
    ggml_backend_tensor_set(w,packed.data(),0,packed.size());
    setenv("SLOT_QUIET","1",1);
    setenv("INKLING_ROUTE","1",1);
    if(policy==7)unsetenv("INKLING_ROUTE");
    else if(policy==4)setenv("SLOT_DYNAMIC","1",1);
    else if(policy>=2)setenv("SLOT_CAPACITY","1",1);
    const int reps=verify?1:32;
    float actual[m*8],ref[m*8];
    Counters counters;
    if(!verify)counters.start();
    auto start=std::chrono::steady_clock::now();
    for(int r=0;r<reps;r++){
        return_state s{};
        int step=0;
        for(auto &a:route){
            Slots permutation{0,1,2,3,4,5,6,7};
            int hints=policy==5?255:0;
            if(policy==6)for(int j=0;j<8;j++){
                int hits=0;
                for(int u=std::max(0,step-5);u<step;u++)for(auto id:route[u])hits+=id==a[j];
                if(hits>=3)hints|=1<<j;
            }
            ggml_backend_tensor_set(hint,&hints,0,sizeof hints);
            if(policy==1 || policy==2 || (policy>=4 && policy<=6))assert(return_plan(&s,a.data(),permutation.data()));
            ggml_backend_tensor_set(ids,a.data(),0,sizeof a);
            ggml_backend_tensor_set(plan,permutation.data(),0,sizeof permutation);
            ggml_backend_tensor_set(x,raw.data()+k*step++,0,ggml_nbytes(x));
            if(verify){
                unsetenv("INKLING_ROUTE");
                assert(ggml_backend_graph_compute(be,graph)==GGML_STATUS_SUCCESS);
                ggml_backend_tensor_get(y,ref,0,sizeof ref);
                ggml_backend_tensor_memset(y,255,0,sizeof ref);
                setenv("INKLING_ROUTE","1",1);
            }
            assert(ggml_backend_graph_compute(be,graph)==GGML_STATUS_SUCCESS);
            if(verify){
                ggml_backend_tensor_get(y,actual,0,sizeof actual);
                for(int j=0;j<m*8;j++)assert(std::isfinite(ref[j]) && ref[j]==actual[j]);
            }
        }
    }
    double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
    if(!verify)counters.finish(argv[3]);
    printf("%d,%zu,%.4f\n",policy,route.size()*reps,us/(route.size()*reps));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
    ggml_threadpool_free(pool);
}
