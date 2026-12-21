#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <string>
static void require(bool ok){ if(!ok) std::abort(); }
int main(int argc,char **argv){
    const bool extra=argc==2 && std::string(argv[1])=="--extra";
    require(argc==1 || extra);
    auto be=ggml_backend_cpu_init();
    require(be);
    std::mt19937 rng(1024);
    if(extra)puts("format,experts,active,width,threads,inactive,scaled,outputs,changed,tokens,repeat");
    else puts("format,experts,active,width,threads,inactive,scaled,outputs,changed");
    for(auto type:{GGML_TYPE_Q4_0,GGML_TYPE_Q4_K,GGML_TYPE_Q5_0,GGML_TYPE_Q6_K})
    for(int n:{8,32,128})for(int k:{1,2,4,8,16}){
        if(k>n || (extra && (n!=32 || k!=8)))continue;
        for(int scenario=0;scenario<(extra?3:1);scenario++)
        for(int scaled:{0,1}){
        const int tokens=scenario==2?2:1;
        const bool repeat=extra && scenario==1;
        auto ctx=ggml_init({16*1024*1024,nullptr,true});
        const int cols=256,m=35;
        auto w=ggml_new_tensor_3d(ctx,type,cols,m,n);
        auto storage=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,extra?2:k,extra?k*tokens:1);
        auto ids=storage;
        if(extra){
            ids=ggml_view_2d(ctx,storage,k,tokens,2*k*sizeof(int),0);
            ids->nb[0]=2*sizeof(int);
        }
        std::vector<float> raw(cols*m*n);
        for(auto &a:raw)a=(int(rng()%500)-250)/200.f;
        std::vector<unsigned char> packed(ggml_nbytes(w));
        require(ggml_quantize_chunk(type,raw.data(),packed.data(),0,m*n,cols,nullptr)==packed.size());
        std::vector<ggml_tensor *> inputs,outputs;
        auto scale=scaled?ggml_new_tensor_1d(ctx,GGML_TYPE_F32,n):nullptr;
        auto graph=ggml_new_graph_custom(ctx,64,false);
        for(int width:{1,k}){
            auto x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,cols,width,tokens);
            auto y=ggml_mul_mat_id(ctx,w,x,ids);
            y->src[3]=scale;
            ggml_build_forward_expand(graph,y);
            inputs.push_back(x);outputs.push_back(y);
        }
        auto buf=ggml_backend_alloc_ctx_tensors(ctx,be);
        require(buf);
        ggml_backend_tensor_set(w,packed.data(),0,packed.size());
        if(scale)ggml_backend_tensor_set(scale,raw.data(),0,ggml_nbytes(scale));
        for(auto x:inputs)ggml_backend_tensor_set(x,raw.data(),0,ggml_nbytes(x));
        for(int threads:{1,2})for(int inactive:{0,1}){
            ggml_backend_cpu_set_n_threads(be,threads);
            std::vector<int> index((extra?2:1)*k*tokens,-1);
            for(int j=0;j<k*tokens;j++)
                index[j*(extra?2:1)]=(inactive && j%k==k-1)?-1:(repeat?1:(3*j+1)%n);
            ggml_backend_tensor_set(storage,index.data(),0,index.size()*sizeof(int));
            std::vector<float> ref(2*m*k*tokens),result(2*m*k*tokens);
            for(int direct=0;direct<2;direct++){
                if(direct)setenv("GGML_CPU_DIRECT_ID","1",1);else unsetenv("GGML_CPU_DIRECT_ID");
                for(auto y:outputs)ggml_backend_tensor_memset(y,255,0,ggml_nbytes(y));
                require(ggml_backend_graph_compute(be,graph)==GGML_STATUS_SUCCESS);
                for(int j=0;j<2;j++)ggml_backend_tensor_get(outputs[j],(direct?result:ref).data()+j*m*k*tokens,0,m*k*tokens*4);
            }
            for(int j=0;j<2;j++){
                int changed=0;
                for(int a=j*m*k*tokens;a<(j+1)*m*k*tokens;a++)changed+=!std::isfinite(ref[a]) || ref[a]!=result[a];
                printf("%d,%d,%d,%lld,%d,%d,%d,%d,%d",int(type),n,k,(long long)inputs[j]->ne[1],threads,inactive,scaled,m*k*tokens,changed);
                if(extra)printf(",%d,%d",tokens,repeat);
                puts("");
                if(changed)return 1;
            }
        }
        ggml_backend_buffer_free(buf);ggml_free(ctx);
        }
    }
    ggml_backend_free(be);
}
