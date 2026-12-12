// Compare a resident real output head on Adreno and the tuned CPU dot kernel.
#include "adreno.hpp"
#include "ggml-cpu.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>

int main(int argc, char **argv) try {
    if (argc != 3) throw std::runtime_error("expected GGUF and shader paths");
    std::ifstream shader(argv[2], std::ios::binary | std::ios::ate);
    auto length = shader.tellg();
    if (length <= 0 || length % 4) throw std::runtime_error("invalid shader");
    std::vector<uint32_t> code(size_t(length) / 4);
    shader.seekg(0);
    shader.read(reinterpret_cast<char *>(code.data()), length);
    ggml_cpu_init();
    ggml_context *metadata = nullptr;
    auto *file = gguf_init_from_file(argv[1], {true, &metadata});
    if (!file) throw std::runtime_error("invalid model");
    auto *tensor = ggml_get_tensor(metadata, "output.weight");
    constexpr int width = 2304;
    if (!tensor || tensor->ne[0] != width || tensor->type != GGML_TYPE_Q6_K ||
        tensor->ne[2] != 1 || tensor->ne[3] != 1)
        throw std::runtime_error("expected Inkling Q6_K output head");
    const int rows = tensor->ne[1];
    const size_t stride = ggml_row_size(tensor->type, width);
    const size_t bytes = stride * rows;
    const auto offset = gguf_get_data_offset(file) + gguf_get_tensor_offset(file, gguf_find_tensor(file, "output.weight"));
    ggml_free(metadata);
    gguf_free(file);
    std::vector<char> weights(bytes);
    std::ifstream model(argv[1], std::ios::binary);
    if (!model.seekg(offset).read(weights.data(), bytes)) throw std::runtime_error("short weight read");
    Adreno gpu;
    gpu.init(code, {bytes, width * sizeof(float), rows * sizeof(float)}, false, bytes);
    std::memcpy(gpu.buffers[0].mapped, weights.data(), bytes);
    gpu.record(width, rows, 1, 4, 1);
    const auto *kernel = ggml_get_type_traits_cpu(GGML_TYPE_Q6_K);
    std::vector<char> packed(ggml_row_size(kernel->vec_dot_type, width));
    std::vector<float> input(width), gpuScores(rows), cpuScores(rows);
    std::mt19937 random(42);
    // Every block contains -127 and has an exactly representable Q8_K scale.
    for (int i=0; i<width; ++i) input[i] = i % 256 == 0 ? -127 : int(random() % 253) - 126;
    std::cout << gpu.name << " rows=" << rows << " width=" << width << std::endl;
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::duration<double, std::milli>;
    std::vector<double> cpuTimes, gpuTimes;
    for (int trial=0; trial<8; ++trial) {
        auto cpuRun = [&] {
            auto start = Clock::now();
            ggml_get_type_traits_cpu(kernel->vec_dot_type)->from_float(input.data(), packed.data(), width);
            #pragma omp parallel for schedule(static) num_threads(12)
            for (int row=0; row<rows; ++row)
                kernel->vec_dot(width, &cpuScores[row], 0, weights.data() + row * stride, 0, packed.data(), 0, 1);
            if (trial >= 1) cpuTimes.push_back(Ms(Clock::now() - start).count());
        };
        auto gpuRun = [&] {
            auto start = Clock::now();
            gpu.compute(input.data(), width * sizeof(float), gpuScores.data(), rows * sizeof(float));
            if (trial >= 1) gpuTimes.push_back(Ms(Clock::now() - start).count());
        };
        if (trial % 2) { gpuRun(); cpuRun(); }
        else { cpuRun(); gpuRun(); }
    }
    double diff=0, norm=0;
    for (int row=0; row<rows; ++row) {
        diff += std::pow(double(cpuScores[row])-gpuScores[row], 2);
        norm += std::pow(double(cpuScores[row]), 2);
    }
    std::sort(cpuTimes.begin(), cpuTimes.end());
    std::sort(gpuTimes.begin(), gpuTimes.end());
    std::cout << "median_cpu_ms=" << cpuTimes[3] << " median_gpu_ms=" << gpuTimes[3]
              << " relative_rms_error=" << std::sqrt(diff/norm) << std::endl;
    return std::sqrt(diff/norm) < 0.0001 ? 0 : 1;
} catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
