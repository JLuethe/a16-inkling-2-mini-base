#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "affinity-plan.h"
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using Slots=std::array<int32_t,8>;
struct Session {
    return_state states[48]{};
    void reset(){ *this=Session{}; }
    Slots schedule(int layer,const Slots& ids){
        Slots plan{};
        assert(layer>=0 && layer<48);
        assert(return_plan(states+layer,ids.data(),plan.data()));
        return plan;
    }
};
int main(int argc,char **argv){
    assert(argc==3);
    auto be=ggml_backend_cpu_init();
    std::mt19937 rng(741);
    puts("format,threads,history,graphs,scores,moved");
    for(auto type:{GGML_TYPE_Q4_0,GGML_TYPE_Q4_K,GGML_TYPE_Q5_0,GGML_TYPE_Q6_K}){
        constexpr int m=35,k=256,n=128;
        auto ctx=ggml_init({1<<20,nullptr,true});
        auto w=ggml_new_tensor_3d(ctx,type,k,m,n);
        auto ids=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,8);
        auto plan=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,8);
        auto graph=ggml_new_graph_custom(ctx,64,false);
        ggml_tensor *out[2], *x[2];
        for(int j=0;j<2;j++){
            x[j]=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,k,j?8:1,1);
            out[j]=ggml_mul_mat_id(ctx,w,x[j],ids);
            out[j]->src[4]=plan;
            ggml_build_forward_expand(graph,out[j]);
        }
        auto buf=ggml_backend_alloc_ctx_tensors(ctx,be);
        assert(buf);
        std::vector<float> raw(k*m*n);
        for(auto &a:raw)a=(int(rng()%500)-250)/200.f;
        std::vector<unsigned char> packed(ggml_nbytes(w));
        assert(ggml_quantize_chunk(type,raw.data(),packed.data(),0,m*n,k,nullptr)==packed.size());
        ggml_backend_tensor_set(w,packed.data(),0,packed.size());
        Session session;
        for(int threads:{1,4})for(int file=1;file<3;file++){
            session.reset();
            ggml_backend_cpu_set_n_threads(be,threads);
            std::ifstream f(argv[file]);
            int steps=0,moved=0,pos;
            std::string name;
            while(f>>name>>pos && name!="shape"){
                Slots a{};
                for(auto &id:a)assert(f>>id);
                int layer=std::stoi(name.substr(13));
                if(pos>=12 || (layer!=0 && layer!=23 && layer!=47))continue;
                auto order=session.schedule(layer,a);
                for(int j=0;j<8;j++){
                    if(pos==0)assert(order[j]==j);
                    moved+=order[j]!=j;
                }
                ggml_backend_tensor_set(ids,a.data(),0,sizeof a);
                ggml_backend_tensor_set(plan,order.data(),0,sizeof order);
                for(auto t:x)ggml_backend_tensor_set(t,raw.data()+steps*k,0,ggml_nbytes(t));
                float ref[2][m*8],result[2][m*8];
                for(int direct=0;direct<2;direct++){
                    if(direct)setenv("INKLING_ROUTE","1",1);else unsetenv("INKLING_ROUTE");
                    for(auto y:out)ggml_backend_tensor_memset(y,255,0,ggml_nbytes(y));
                    assert(ggml_backend_graph_compute(be,graph)==GGML_STATUS_SUCCESS);
                    for(int j=0;j<2;j++)ggml_backend_tensor_get(out[j],direct?result[j]:ref[j],0,sizeof ref[j]);
                }
                for(int j=0;j<2;j++)for(int i=0;i<m*8;i++)
                    assert(std::isfinite(ref[j][i]) && ref[j][i]==result[j][i]);
                steps++;
            }
            assert(steps==36 && moved>0);
            printf("%s,%d,%d,%d,%d,%d\n",ggml_type_name(type),threads,file,steps,steps*m*16,moved);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(be);
}
