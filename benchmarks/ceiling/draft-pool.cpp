// Give the one-loop draft the same explicit CPU worker pool policy as the target.
// This preload is for one local, serialized benchmark server.
#include "llama.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

static llama_context *draft = nullptr;
static ggml_threadpool_t pool = nullptr;

extern "C" llama_context *llama_init_from_model(llama_model *model, llama_context_params params) {
    static auto init = reinterpret_cast<decltype(&llama_init_from_model)>(
        dlsym(RTLD_NEXT, "llama_init_from_model"));
    if (!init) std::abort();
    auto *ctx = init(model, params);
    char loops[16] = {};
    if (ctx && llama_model_meta_val_str(model, "inkling2_loop.loop.count", loops, sizeof(loops)) > 0
        && std::strcmp(loops, "1") == 0) {
        if (draft || params.n_threads != 12 || params.n_threads_batch != 12) std::abort();
        auto settings = ggml_threadpool_params_default(12);
        for (int i = 6; i <= 17; ++i) settings.cpumask[i] = true;
        settings.strict_cpu = true;
        pool = ggml_threadpool_new(&settings);
        if (!pool) std::abort();
        llama_attach_threadpool(ctx, pool, nullptr);
        draft = ctx;
        std::fputs("Attached explicit 12-worker pool to one-loop draft\n", stderr);
    }
    return ctx;
}

extern "C" void llama_free(llama_context *ctx) {
    static auto release = reinterpret_cast<decltype(&llama_free)>(dlsym(RTLD_NEXT, "llama_free"));
    if (!release) std::abort();
    if (ctx && ctx == draft) {
        llama_synchronize(ctx);
        llama_detach_threadpool(ctx);
        ggml_threadpool_free(pool);
        pool = nullptr;
        draft = nullptr;
    }
    release(ctx);
}
