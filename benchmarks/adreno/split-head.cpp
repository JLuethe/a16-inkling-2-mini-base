// One immutable GGUF per benchmark process. GGML joins workers at the graph node boundary.
#include "adreno.hpp"
#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>

namespace {
constexpr int width = 2304, rows = 201024, gpuRows = rows / 3;
constexpr size_t stride = (width / QK_K) * sizeof(block_q6_K);

struct Head {
    Adreno gpu;
    const void *source;
    Head(const void *weights) : source(weights) {
        auto path = std::getenv("INKLING_HEAD_SPV");
        if (!path) throw std::runtime_error("missing shader path");
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        auto bytes = f.tellg();
        if (bytes <= 0 || bytes % 4) throw std::runtime_error("invalid shader");
        std::vector<uint32_t> code(size_t(bytes)/4);
        f.seekg(0);
        if (!f.read(reinterpret_cast<char *>(code.data()), bytes)) throw std::runtime_error("short shader read");
        gpu.init(code, {stride * gpuRows, width * sizeof(float), gpuRows * sizeof(float)}, false, stride * gpuRows);
        std::memcpy(gpu.buffers[0].mapped, weights, stride * gpuRows);
        gpu.record(width, gpuRows, 1, 4, 1);
        std::fprintf(stderr, "Inkling head: %d/%d rows on %s\n", gpuRows, rows, gpu.name.c_str());
    }
};
}

extern "C" bool ggml_cpu_extra_compute_forward(ggml_compute_params *params, ggml_tensor *dst) {
    using Forward = bool (*)(ggml_compute_params *, ggml_tensor *);
    static auto original = reinterpret_cast<Forward>(dlsym(RTLD_NEXT, "ggml_cpu_extra_compute_forward"));
    if (!original) { std::fputs("missing GGML backend symbol\n", stderr); std::abort(); }
    auto w = dst->src[0], x = dst->src[1];
    if (params->use_ref || params->nth < 2 || dst->op != GGML_OP_MUL_MAT || !w || !x ||
        std::strcmp(w->name, "output.weight") || w->type != GGML_TYPE_Q6_K ||
        w->ne[0] != width || ggml_nrows(w) != rows || w->ne[1] != rows ||
        x->type != GGML_TYPE_F32 || ggml_nelements(x) != width || x->ne[0] != width ||
        dst->type != GGML_TYPE_F32 || ggml_nelements(dst) != rows ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(dst))
        return original(params, dst);
    const auto *kernel = ggml_get_type_traits_cpu(w->type);
    block_q8_K activation[width / QK_K];
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(static_cast<const float *>(x->data), activation, width);
    float *scores = static_cast<float *>(dst->data);
    if (params->ith == 0) {
        try {
            static Head head(w->data);
            if (head.source != w->data) throw std::runtime_error("weights changed during benchmark");
            float input[width];
            for (int i=0; i<width; ++i)
                input[i] = activation[i/QK_K].d * activation[i/QK_K].qs[i%QK_K];
            head.gpu.compute(input, sizeof(input), scores, gpuRows * sizeof(float));
        } catch (const std::exception &e) {
            std::fprintf(stderr, "head benchmark failed: %s\n", e.what());
            std::_Exit(1);
        }
    } else {
        const int begin = gpuRows + (rows - gpuRows) * (params->ith - 1) / (params->nth - 1);
        const int end = gpuRows + (rows - gpuRows) * params->ith / (params->nth - 1);
        for (int i=begin; i<end; ++i)
            kernel->vec_dot(width, scores+i, 0, static_cast<const char *>(w->data)+i*stride, 0, activation, 0, 1);
    }
    return true;
}
