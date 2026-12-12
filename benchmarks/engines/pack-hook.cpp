// The packaged CLI exposes only the default CPU buffer in its -ot parser.
#include "packing.hpp"
#include <dlfcn.h>
extern "C" llama_model *llama_model_load_from_file(const char *path, llama_model_params params) {
    static auto real = reinterpret_cast<decltype(&llama_model_load_from_file)>(
        dlsym(RTLD_NEXT, "llama_model_load_from_file"));
    if (!real) std::abort();
    llama_model_tensor_buft_override overrides[2] = {};
    select_packing("q4packed", params, overrides);
    return real(path, params);
}
