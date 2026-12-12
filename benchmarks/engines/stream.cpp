#include "adreno-stream.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <sched.h>
#include <unistd.h>

static double now() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static double ready() {
    std::puts("ready");
    std::fflush(stdout);
    double end;
    if (std::scanf("%lf", &end) != 1)
        std::abort();
    return end;
}
static void cpu(int first, int count) {
    constexpr size_t slice = 128u << 20;
    auto *data = static_cast<char *>(std::aligned_alloc(4096, slice * count));
    if (!data)
        std::abort();
    double end = 0, start = 0;
    bool done = false;
    omp_set_dynamic(0);
#pragma omp parallel num_threads(count)
    {
        int id = omp_get_thread_num();
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(first + id, &mask);
        if (omp_get_num_threads() != count || sched_setaffinity(0, sizeof(mask), &mask))
            std::abort();
        char *base = data + slice * id;
        std::memset(base, id + 1, slice);
#pragma omp barrier
#pragma omp masked
        end = ready();
        for (;;) {
#pragma omp barrier
#pragma omp masked
            {
                start = now();
                done = start >= end;
            }
#pragma omp barrier
            if (done)
                break;
            for (size_t pos = 0; pos < slice; pos += 128)
                asm volatile(
                    "ldp q0,q1,[%0]\n ldp q2,q3,[%0,#32]\n ldp q4,q5,[%0,#64]\n ldp q6,q7,[%0,#96]" ::"r"(
                        base + pos)
                    : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "memory");
#pragma omp barrier
#pragma omp masked
            std::printf("%.9f %.9f %zu\n", start, now(), slice * count);
        }
    }
    std::free(data);
}
static void gpu(char **argv) {
    std::ifstream file(argv[2], std::ios::binary | std::ios::ate);
    auto size = file.tellg();
    if (size <= 0)
        throw std::runtime_error("missing shader");
    std::vector<uint32_t> code(size_t(size) / 4);
    file.seekg(0);
    file.read(reinterpret_cast<char *>(code.data()), size);
    size_t bytes = 256u << 20;
    int width = std::atoi(argv[3]), loads = std::atoi(argv[4]), lanes = std::atoi(argv[5]);
    size_t threads = bytes / (4 * width * loads);
    Adreno a;
    a.init(code, {bytes, 4, 4 * threads});
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(a.physical, &mp);
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(a.device, a.buffers[0].handle, &req);
    for (unsigned i = 0; i < mp.memoryTypeCount; ++i)
        if (req.memoryTypeBits & (1u << i))
            std::fprintf(stderr, "type=%u flags=%u\n", i, mp.memoryTypes[i].propertyFlags);
    auto *input = static_cast<uint32_t *>(a.buffers[0].mapped);
    for (size_t i = 0; i < bytes / 4; ++i)
        input[i] = uint32_t(i);
    VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    range.memory = a.buffers[0].memory;
    range.size = VK_WHOLE_SIZE;
    VK_TRY(vkFlushMappedMemoryRanges(a.device, 1, &range));
    a.record(1, threads / lanes, 1);
    auto submit = [&] {
        VK_TRY(vkResetFences(a.device, 1, &a.fence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &a.cmd;
        VK_TRY(vkQueueSubmit(a.queue, 1, &si, a.fence));
        VK_TRY(vkWaitForFences(a.device, 1, &a.fence, VK_TRUE, UINT64_MAX));
    };
    submit();
    auto *out = static_cast<const uint32_t *>(a.buffers[2].mapped);
    for (size_t i = 0; i < threads; ++i) {
        uint64_t n = width * loads, start = ((i / lanes) * lanes * loads + i % lanes) * width;
        uint32_t expected =
            n * start + uint64_t(width) * width * lanes * loads * (loads - 1) / 2 + n * (width - 1) / 2;
        if (out[i] != expected)
            throw std::runtime_error("bad read checksum");
    }
    double end = ready();
    while (now() < end) {
        double start = now();
        submit();
        std::printf("%.9f %.9f %zu\n", start, now(), bytes);
    }
}
int main(int argc, char **argv) try {
    if (argc == 4 && std::string(argv[1]) == "cpu")
        cpu(std::atoi(argv[2]), std::atoi(argv[3]));
    else if (argc == 6 && std::string(argv[1]) == "gpu")
        gpu(argv);
    else
        return 2;
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
