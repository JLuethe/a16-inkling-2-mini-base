// LD_PRELOAD audit for one raw completion. Hash the final F32 scores as soon
// as GGML finishes each single-token graph, before the sampler reads them.
#include "ggml-cpu.h"
#include <openssl/evp.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" ggml_status ggml_graph_compute(ggml_cgraph *graph, ggml_cplan *plan) {
    static auto compute = reinterpret_cast<decltype(&ggml_graph_compute)>(dlsym(RTLD_NEXT, "ggml_graph_compute"));
    if (!compute) std::abort();
    const auto status = compute(graph, plan);
    const int n = ggml_graph_n_nodes(graph);
    if (status != GGML_STATUS_SUCCESS || !n) return status;
    const auto *first = ggml_graph_node(graph, 0);
    const auto *last = ggml_graph_node(graph, n-1);
    if (first->op != GGML_OP_GET_ROWS || ggml_nelements(first->src[1]) != 1 ||
        std::strcmp(last->name, "result_output") != 0 || last->type != GGML_TYPE_F32 ||
        ggml_nelements(last) != 200058 || !ggml_is_contiguous(last)) return status;
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned int len = 0;
    if (EVP_Digest(last->data, ggml_nbytes(last), hash, &len, EVP_sha256(), nullptr) != 1) std::abort();
    char line[65];
    for (unsigned i=0; i<len; ++i) std::snprintf(line+2*i, 3, "%02x", hash[i]);
    std::fprintf(stderr, "single-token logits %s\n", line);
    return status;
}
