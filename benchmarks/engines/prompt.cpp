// Warm raw completion driver. The hybrid route transfers the whole recurrent/KV
// sequence and evaluates the final prompt token on the CPU before emitting text.
#include "packing.hpp"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <memory>
#include <string>
#include <vector>
static const char *phase = "setup";
static int gpuCalls[2], cpuCalls[2];
extern "C" ggml_status ggml_backend_graph_compute_async(ggml_backend_t b, ggml_cgraph *g) {
    static auto real =
        (decltype(&ggml_backend_graph_compute_async))dlsym(RTLD_NEXT, "ggml_backend_graph_compute_async");
    if (!real)
        std::abort();
    if (strcmp(phase, "setup")) {
        int idx = !strcmp(phase, "decode");
        if (strstr(ggml_backend_name(b), "Vulkan"))
            ++gpuCalls[idx];
        else
            ++cpuCalls[idx];
    }
    return real(b, g);
}
static double sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Model {
    llama_model *model;
    llama_context *ctx;
    ggml_threadpool_t pool;
    Model(const char *path, ggml_backend_dev_t device, int layers, const std::string &packing = "") {
        ggml_backend_dev_t devs[] = {device, nullptr};
        auto mp = llama_model_default_params();
        mp.devices = devs;
        mp.n_gpu_layers = layers;
        mp.use_extra_bufts = false;
        llama_model_tensor_buft_override overrides[2] = {};
        select_packing(packing, mp, overrides);
        model = llama_model_load_from_file(path, mp);
        if (!model)
            throw std::runtime_error("model load");
        auto cp = llama_context_default_params();
        cp.n_ctx = 2304;
        cp.n_batch = 512;
        cp.n_ubatch = 256;
        cp.n_threads = 12;
        cp.n_threads_batch = 12;
        cp.n_seq_max = 1;
        ctx = llama_init_from_model(model, cp);
        if (!ctx)
            throw std::runtime_error("context init");
        auto pp = ggml_threadpool_params_default(12);
        for (int i = 6; i < 18; i++)
            pp.cpumask[i] = true;
        pp.strict_cpu = true;
        pool = ggml_threadpool_new(&pp);
        llama_attach_threadpool(ctx, pool, nullptr);
    }
    void eval(llama_token *ids, int count) {
        if (llama_decode(ctx, llama_batch_get_one(ids, count)))
            throw std::runtime_error("decode failed");
        llama_synchronize(ctx);
    }
    ~Model() {
        llama_detach_threadpool(ctx);
        llama_free(ctx);
        ggml_threadpool_free(pool);
        llama_model_free(model);
    }
};
int main(int argc, char **argv) try {
    if (argc != 4)
        return 2;
    std::string mode = argv[1];
    int n = std::stoi(argv[2]);
    ggml_backend_load_all();
    llama_backend_init();
    auto gpu = ggml_backend_dev_by_name("Vulkan0");
    bool hybrid = mode == "handoff", vk = hybrid || mode == "threshold";
    if (vk && !gpu)
        throw std::runtime_error("Vulkan0 missing");
    Model cpu(argv[3], mode == "threshold" ? gpu : nullptr, 0, mode);
    std::unique_ptr<Model> prompt;
    if (hybrid)
        prompt.reset(new Model(argv[3], gpu, 99));
    auto &prefill = hybrid ? *prompt : cpu;
    auto vocab = llama_model_get_vocab(cpu.model);
    std::string text;
    for (int i = 0; i < 240; i++)
        text += "Notebook entry " + std::to_string(i) + ". Shelf " + char('A' + i % 26) + " holds " +
                std::to_string(13 * i + 7) + " books from the " + std::to_string(1945 + i) + " collection.\n";
    std::vector<llama_token> ids(text.size() + 16);
    int nt = llama_tokenize(vocab, text.c_str(), text.size(), ids.data(), ids.size(), true, false);
    if (nt < n)
        throw std::runtime_error("insufficient prompt");
    // Prime both contexts, then start with empty sequence state.
    cpu.eval(ids.data(), 1);
    llama_memory_clear(llama_get_memory(cpu.ctx), true);
    if (hybrid) {
        prefill.eval(ids.data(), 1);
        llama_memory_clear(llama_get_memory(prefill.ctx), true);
    }
    auto start = sec();
    phase = "prompt";
    int want = n - int(hybrid);
    for (int pos = 0; pos < want; pos += 512)
        prefill.eval(ids.data() + pos, std::min(512, want - pos));
    size_t bytes = 0;
    double transfer = 0;
    if (hybrid) {
        auto before = sec();
        bytes = llama_state_seq_get_size(prefill.ctx, 0);
        std::vector<uint8_t> state(bytes);
        if (!bytes || llama_state_seq_get_data(prefill.ctx, state.data(), bytes, 0) != bytes ||
            llama_state_seq_set_data(cpu.ctx, state.data(), bytes, 0) != bytes)
            throw std::runtime_error("sequence transfer failed");
        transfer = sec() - before;
        cpu.eval(ids.data() + n - 1, 1);
    }
    double first = 0, decodeStart = sec();
    std::string output;
    phase = "decode";
    int nv = llama_vocab_n_tokens(vocab);
    for (int i = 0; i < 16; i++) {
        auto scores = llama_get_logits_ith(cpu.ctx, -1);
        llama_token token = std::max_element(scores, scores + nv) - scores;
        char piece[512];
        int l = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, false);
        if (l < 0)
            throw std::runtime_error("long token");
        output.append(piece, l);
        if (l && !first)
            first = sec() - start;
        if (i != 15)
            cpu.eval(&token, 1);
    }
    double decodeRate = 15 / (sec() - decodeStart);
    std::printf("result %s %d %.6f %.6f %zu %.4f %d %d %d %d ", argv[1], n, first, transfer, bytes,
                decodeRate, cpuCalls[0], gpuCalls[0], cpuCalls[1], gpuCalls[1]);
    for (unsigned char c : output)
        std::printf("%02x", c);
    std::puts("");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
