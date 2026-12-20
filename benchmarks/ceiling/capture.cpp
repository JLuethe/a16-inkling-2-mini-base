// CPU-only fixed text probe for llama.cpp b12973. Redirect stdout to a local route log.
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <cmath>

static bool observe(ggml_tensor *t, bool ask, void *) {
    if (ask) return std::strncmp(t->name,"ffn_moe_topk-",13)==0;
    if (t->type!=GGML_TYPE_I32 || t->ne[0]>256 || t->ne[0]<=0) return false;
    for (int j=0;j<t->ne[1];++j) {
        int ids[256];
        ggml_backend_tensor_get(t,ids,j*t->nb[1],t->ne[0]*sizeof(int));
        std::printf("%s %d",t->name,j);
        for (int i=0;i<t->ne[0];++i) std::printf(" %d",ids[i]);
        std::puts("");
    }
    return true;
}
int main(int argc,char **argv) {
    if (argc!=4) return 2;
    std::ifstream input(argv[2]);
    std::string text((std::istreambuf_iterator<char>(input)),{});
    if (text.empty() || text.size()>8192) return 3;
    llama_backend_init();
    auto m=llama_model_default_params();
    m.n_gpu_layers=0;
    m.use_extra_bufts=false;
    auto model=llama_model_load_from_file(argv[1],m);
    if (!model) return 4;
    auto vocab=llama_model_get_vocab(model);
    llama_token tok[256];
    int n=llama_tokenize(vocab,text.data(),text.size(),tok,256,true,false);
    if (n<2 || n>256) return 5;
    auto c=llama_context_default_params();
    c.n_ctx=512;
    c.n_threads=c.n_threads_batch=2;
    c.offload_kqv=c.op_offload=false;
    c.cb_eval=observe;
    auto ctx=llama_init_from_model(model,c);
    if (!ctx) return 6;
    auto b=llama_batch_ext_init(ctx);
    if (!b) return 7;
    for (llama_pos i=0;i<n;i++) {
        auto j=llama_batch_ext_add_token(b,0,tok[i]);
        if (j<0 || !llama_batch_ext_set_pos(b,j,&i) || !llama_batch_ext_set_output_logits(b,j,true)) return 8;
    }
    if (llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b)) return 9;
    int width=llama_vocab_n_tokens(vocab);
    std::ofstream out(argv[3],std::ios::binary);
    for (int i=0;i<n;i++) {
        auto row=llama_get_logits_ith(ctx,i);
        if (!row) return 10;
        for (int k=0;k<width;k++) if (!std::isfinite(row[k])) return 11;
        out.write(reinterpret_cast<const char*>(row),width*sizeof(float));
    }
    out.close();
    if (!out.good()) return 12;
    std::printf("shape %d %d\n",n,width);
    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
