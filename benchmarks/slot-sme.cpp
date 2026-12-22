// Compare a complete routed prompt operator with pinned CPU_REPACK.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <vector>
extern "C" void quantize_row_q4_K_ref(const float*,void*,int64_t);
extern "C" void x2_bank_panel(int,const unsigned char*,const unsigned char*,float*,int,int,int,int,int);
extern "C" int x2_bank_vl();
extern "C" int x2_available();
constexpr int E=128,M=512,K=256,A=8;
#include "slot-sme-node.h"
int main(int argc,char **argv){
    assert(argc==2 && x2_available() && x2_bank_vl());
    std::ifstream f(argv[1]);
    std::string name;
    int pos;
    std::vector<int> routes;
    while(f>>name>>pos && name=="ffn_moe_topk-0"){
        assert(pos*A==int(routes.size()));
        for(int i=0,e;i<A;i++){
            assert(f>>e && e>=0 && e<E);
            routes.push_back(e);
        }
    }
    const int n=routes.size()/A;
    assert(n>0 && n<=108);
    auto be=ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be,4);
    auto reg=ggml_backend_cpu_reg();
    auto extra=reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
        ggml_backend_reg_get_proc_address(reg,"ggml_backend_dev_get_extra_bufts"));
    assert(extra);
    auto types=extra(ggml_backend_reg_dev_get(reg,0));
    while(*types && strcmp(ggml_backend_buft_name(*types),"CPU_REPACK"))++types;
    assert(*types);
    auto wctx=ggml_init({1<<20,nullptr,true});
    auto w=ggml_new_tensor_3d(wctx,GGML_TYPE_Q4_K,K,M,E);
    auto wb=ggml_backend_alloc_ctx_tensors_from_buft(wctx,*types);
    assert(wb && w->extra);
    std::vector<unsigned char> packed(ggml_nbytes(w));
    std::vector<float> src(K*M);
    std::mt19937 rng(412);
    for(int e=0;e<E;e++){
        for(auto &v:src)v=(int(rng()%4097)-2048)/1024.f;
        quantize_row_q4_K_ref(src.data(),packed.data()+e*M*144,K*M);
    }
    ggml_backend_tensor_set(w,packed.data(),0,packed.size());
    auto ctx=ggml_init({1<<20,nullptr,true});
    auto ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,A,n);
    auto x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,K,A,n);
    auto y=ggml_mul_mat_id(ctx,w,x,ids);
    auto graph=ggml_new_graph_custom(ctx,32,false);
    ggml_build_forward_expand(graph,y);
    auto natural=ggml_new_tensor_3d(ctx,GGML_TYPE_Q4_K,K,M,E);
    ggml_tensor *args[]={natural,x,ids};
    auto alt=ggml_custom_4d(ctx,GGML_TYPE_F32,M,A,n,1,args,3,routed,4,nullptr);
    auto ag=ggml_new_graph_custom(ctx,32,false);
    ggml_build_forward_expand(ag,alt);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,be);
    assert(buf);
    ggml_backend_tensor_set(natural,packed.data(),0,packed.size());
    std::vector<float> in(n*A*K);
    auto out=static_cast<float*>(alt->data);
    puts("pair,stock_us,routed_us,changed,peak");
    for(int trial=-1;trial<36;trial++){
        for(auto &v:in)v=(int(rng()%4097)-2048)/2048.f;
        ggml_backend_tensor_set(x,in.data(),0,ggml_nbytes(x));
        std::rotate(routes.begin(),routes.begin()+A,routes.end());
        ggml_backend_tensor_set(ids,routes.data(),0,ggml_nbytes(ids));
        std::fill_n(out,n*A*M,NAN);
        double us[2];
        for(int step=0;step<2;step++){
            int candidate=(step+trial+1)%2;
            auto start=std::chrono::steady_clock::now();
            assert(ggml_backend_graph_compute(be,candidate?ag:graph)==GGML_STATUS_SUCCESS);
            us[candidate]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        }
        int changed=0;
        float peak=0;
        for(size_t i=0;i<size_t(ggml_nelements(alt));i++){
            float v=static_cast<float*>(y->data)[i];
            assert(std::isfinite(v)&&std::isfinite(out[i]));
            changed+=out[i]!=v;
            peak=std::max(peak,std::abs(out[i]-v));
        }
        if(trial>=0)printf("%d,%.3f,%.3f,%d,%.9g\n",trial,us[0],us[1],changed,peak);
    }
    ggml_backend_buffer_free(buf);ggml_backend_buffer_free(wb);
    ggml_free(ctx);ggml_free(wctx);ggml_backend_free(be);
}
