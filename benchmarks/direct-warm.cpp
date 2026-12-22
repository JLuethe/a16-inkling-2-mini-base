#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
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
using Route=std::array<int32_t,8>;
int main(int argc,char **argv){
    assert(argc==2);
    std::ifstream file(argv[1]);
    int pos;
    std::string name;
    std::vector<Route> routes;
    while(file>>name>>pos && name=="ffn_moe_topk-0"){
        assert(pos==int(routes.size()));
        Route ids;
        for(int i=0;i<8;i++){
            assert(file>>ids[i] && ids[i]>=0 && ids[i]<128);
            for(int j=0;j<i;j++)assert(ids[j]!=ids[i]);
        }
        routes.push_back(ids);
    }
    assert(routes.size()==108);
    std::mt19937 rng(443);
    auto be=ggml_backend_cpu_init();
    const bool pinned=getenv("LAB_PIN_WORKERS");
    const int threads=getenv("LAB_ONE_WORKER")?1:4;
    ggml_threadpool_t pool=nullptr;
    if(pinned){
        auto params=ggml_threadpool_params_default(threads);
        params.strict_cpu=true;
        for(int i=0;i<threads;i++)params.cpumask[i+6]=true;
        pool=ggml_threadpool_new(&params);
        assert(pool);
        ggml_backend_cpu_set_threadpool(be,pool);
    }
    ggml_backend_cpu_set_n_threads(be,threads);
    constexpr int k=256,m=512,n=128;
    std::vector<float> values(k*m*n),inputs(k*8*108);
    for(auto *v:{&values,&inputs})for(float &x:*v)x=(int(rng()%2049)-1024)/1024.f;
    puts("type,width,pair,stock_us,direct_us,changed");
    for(auto type:{GGML_TYPE_Q4_0,GGML_TYPE_Q4_K})for(int width:{1,8}){
        auto ctx=ggml_init({1<<20,nullptr,true});
        auto w=ggml_new_tensor_3d(ctx,type,k,m,n);
        auto ids=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,8);
        auto x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,k,width,1);
        auto y=ggml_mul_mat_id(ctx,w,x,ids);
        auto g=ggml_new_graph_custom(ctx,32,false);
        ggml_build_forward_expand(g,y);
        auto buf=ggml_backend_alloc_ctx_tensors(ctx,be);
        assert(buf);
        assert(ggml_quantize_chunk(type,values.data(),w->data,0,m*n,k,nullptr)==ggml_nbytes(w));
        std::vector<float> result[2];
        for(auto &r:result)r.resize(routes.size()*m*8);
        for(int pair=-1;pair<12;pair++){
            double us[2]={};
            for(int s=0;s<2;s++){
                int direct=(pair+1+s)%2;
                if(direct)setenv("GGML_CPU_DIRECT_ID","1",1);else unsetenv("GGML_CPU_DIRECT_ID");
                for(size_t i=0;i<routes.size();i++){
                    ggml_backend_tensor_set(ids,routes[i].data(),0,ggml_nbytes(ids));
                    ggml_backend_tensor_set(x,&inputs[i*k*8],0,ggml_nbytes(x));
                    ggml_backend_tensor_memset(y,255,0,ggml_nbytes(y));
                    auto start=std::chrono::steady_clock::now();
                    assert(ggml_backend_graph_compute(be,g)==GGML_STATUS_SUCCESS);
                    us[direct]+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
                    ggml_backend_tensor_get(y,&result[direct][i*m*8],0,ggml_nbytes(y));
                }
            }
            int changed=0;
            for(size_t i=0;i<result[0].size();i++)
                changed+=!std::isfinite(result[0][i]) || result[0][i]!=result[1][i];
            if(pair>=0 || changed)printf("%s,%d,%d,%.3f,%.3f,%d\n",ggml_type_name(type),width,pair,us[0]/108,us[1]/108,changed);
            if(changed)return 1;
        }
        ggml_backend_buffer_free(buf);ggml_free(ctx);
    }
    ggml_backend_free(be);
    if(pool)ggml_threadpool_free(pool);
}
