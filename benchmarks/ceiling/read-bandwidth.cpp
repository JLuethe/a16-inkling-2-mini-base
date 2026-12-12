// Read every byte of a 1.5 GiB resident anonymous array on 12 pinned Arm cores.
// KEEP the loads even though their values are discarded. Exclude first touch.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <sched.h>

int main() {
    constexpr size_t slice = 128u << 20;
    constexpr int workers = 12;
    auto *data = static_cast<char *>(std::aligned_alloc(4096, slice * workers));
    if (!data) return 1;
    omp_set_dynamic(0);
    using Clock = std::chrono::steady_clock;
    Clock::time_point start;
    #pragma omp parallel num_threads(workers)
    {
        const int id = omp_get_thread_num();
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(6 + id, &mask);
        if (omp_get_num_threads() != workers || sched_setaffinity(0, sizeof(mask), &mask)) std::abort();
        char *base = data + id * slice;
        std::memset(base, id+1, slice);
        for (int trial = 0; trial < 12; ++trial) {
            #pragma omp barrier
            #pragma omp masked
            start = Clock::now();
            #pragma omp barrier
            for (size_t pos = 0; pos < slice; pos += 128) {
                asm volatile("ldp q0,q1,[%0]\n ldp q2,q3,[%0,#32]\n ldp q4,q5,[%0,#64]\n ldp q6,q7,[%0,#96]"
                             :: "r"(base+pos) : "v0","v1","v2","v3","v4","v5","v6","v7","memory");
            }
            #pragma omp barrier
            #pragma omp masked
            {
                double seconds = std::chrono::duration<double>(Clock::now()-start).count();
                std::printf("%d,%.3f\n", trial, (slice * workers) / seconds / 1e9);
            }
        }
    }
    std::free(data);
}
