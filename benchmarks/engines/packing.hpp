#pragma once
#include "llama.h"
#include <cstring>
#include <stdexcept>
#include <string>

inline void select_packing(const std::string &packing, llama_model_params &mp,
                           llama_model_tensor_buft_override (&overrides)[2]) {
    if (packing == "kleidi" || packing == "q4packed") {
        const bool experts = packing == "q4packed";
        const char *buffer = experts ? "CPU_REPACK" : "CPU_KLEIDIAI";
        const char *pattern = experts ? R"(blk\.[0-9]+\.ffn_(gate_up|down)_exps\.weight)"
                                      : R"(blk\.[0-9]+\.attn_(q|k|gate|output)\.weight)";
        auto dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        auto reg = ggml_backend_dev_backend_reg(dev);
        using Extra = ggml_backend_buffer_type_t *(*)(ggml_backend_dev_t);
        auto extra = (Extra)ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
        if (extra)
            for (auto t = extra(dev); *t; ++t)
                if (!strcmp(ggml_backend_buft_name(*t), buffer))
                    overrides[0] = {pattern, *t};
        if (!overrides[0].buft)
            throw std::runtime_error(buffer);
        mp.tensor_buft_overrides = overrides;
    }
}
