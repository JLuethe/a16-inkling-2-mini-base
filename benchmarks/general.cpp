#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
static void require(bool ok){ if(!ok) std::abort(); }
int main(){
    auto be=ggml_backend_cpu_init();
    require(be);
    std::mt19937 rng(1024);
    puts("format,experts,active,width,threads,inactive,scaled,outputs,changed");
    for(auto type:{GGML_TYPE_Q4_0,GGML_TYPE_Q4_K,GGML_TYPE_Q5_0,GGML_TYPE_Q6_K})
    for(int n:{8,32,128})for(int k:{1,2,4,8,16}){
        if(k>n)continue;
        for(int scaled:{0,1}){
        auto ctx=ggml_init({16*1024*1024,nullptr,true});
        const int cols=256,m=35;
        auto w=ggml_new_tensor_3d(ctx,type,cols,m,n);
        auto ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,k,1);
        std::vector<float> raw(cols*m*n);
        for(auto &a:raw)a=(int(rng()%500)-250)/200.f;
        std::vector<unsigned char> packed(ggml_nbytes(w));
        require(ggml_quantize_chunk(type,raw.data(),packed.data(),0,m*n,cols,nullptr)==packed.size());
        std::vector<ggml_tensor *> inputs,outputs;
        auto scale=scaled?ggml_new_tensor_1d(ctx,GGML_TYPE_F32,n):nullptr;
        auto graph=ggml_new_graph_custom(ctx,64,false);
        for(int width:{1,k}){
            auto x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,cols,width,1);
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
            std::vector<int> index(k);
            for(int j=0;j<k;j++)index[j]=(inactive && j==k-1)?-1:(3*j+1)%n;
            ggml_backend_tensor_set(ids,index.data(),0,index.size()*sizeof(int));
            std::vector<float> ref(2*m*k),result(2*m*k);
            for(int direct=0;direct<2;direct++){
                if(direct)setenv("GGML_CPU_DIRECT_ID","1",1);else unsetenv("GGML_CPU_DIRECT_ID");
                for(auto y:outputs)ggml_backend_tensor_memset(y,255,0,ggml_nbytes(y));
                require(ggml_backend_graph_compute(be,graph)==GGML_STATUS_SUCCESS);
                for(int j=0;j<2;j++)ggml_backend_tensor_get(outputs[j],(direct?result:ref).data()+j*m*k,0,m*k*4);
            }
            for(int j=0;j<2;j++){
                int changed=0;
                for(int a=j*m*k;a<(j+1)*m*k;a++)changed+=!std::isfinite(ref[a]) || ref[a]!=result[a];
                printf("%d,%d,%d,%lld,%d,%d,%d,%d,%d\n",int(type),n,k,(long long)inputs[j]->ne[1],threads,inactive,scaled,m*k,changed);
                if(changed)return 1;
            }
        }
        ggml_backend_buffer_free(buf);ggml_free(ctx);
        }
    }
    ggml_backend_free(be);
}
