#include "adreno.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    std::ifstream f(argv[1], std::ios::ate | std::ios::binary);
    auto len = f.tellg();
    if (len <= 0)
        return 1;
    std::vector<uint32_t> shader(size_t(len) / 4);
    f.seekg(0);
    f.read((char *)shader.data(), len);
    Adreno gpu;
    gpu.init(shader, {4, 4, 4});
    gpu.record(1, 1, 1);
    std::vector<double> us;
    uint32_t x = 0, y = 0;
    for (int i = 0; i < 220; ++i) {
        auto a = std::chrono::steady_clock::now();
        gpu.compute(&x, 4, &y, 4);
        if (y != 7)
            return 1;
        if (i >= 20)
            us.push_back(
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count());
    }
    std::sort(us.begin(), us.end());
    std::cout << "median_us,p95_us\n" << us[100] << "," << us[189] << "\n";
}
