// Dependent reads of one 72 KiB expert after touching other experts on one core.
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
#include <string>
#include "slot-counters.h"

constexpr unsigned lines=512*144/64;
struct alignas(64) Line { unsigned next; };
static_assert(sizeof(Line)==64);
static unsigned follow(const Line *p,unsigned index,unsigned n){
    for(unsigned i=0;i<n;i++)index=p[index].next;
    asm volatile("" : "+r"(index) : : "memory");
    return index;
}
int main(){
    std::vector<Line> arena(lines*128);
    std::vector<unsigned> order(lines);
    std::iota(order.begin(),order.end(),0);
    std::mt19937 rng(3832);
    for(unsigned e=0;e<128;e++){
        std::shuffle(order.begin(),order.end(),rng);
        for(unsigned i=0;i<lines;i++)arena[e*lines+order[i]].next=e*lines+order[(i+1)%lines];
    }
    Counters pmu;
    pmu.start();
    int fd=-1;
    for(auto &e:pmu.events)if(e.name=="l2d_cache_refill"){
        assert(fd<0);
        fd=e.fd;
    }
    assert(fd>=0);
    auto sample=[&](){
        Counters::Sample v{};
        assert(read(fd,&v,sizeof v)==sizeof v && v.running==v.enabled);
        return v.count;
    };
    puts("round,gap_experts,kib,ns,l2_refill");
    std::vector<unsigned> gaps{0,1,2,4,8,16,32,64,96,127};
    for(int trial=0;trial<31;trial++){
        std::shuffle(gaps.begin(),gaps.end(),rng);
        for(auto g:gaps){
            assert(!follow(arena.data(),0,lines));
            for(unsigned e=1;e<=g;e++)assert(follow(arena.data(),e*lines,lines)==e*lines);
            auto before=sample();
            auto t=std::chrono::steady_clock::now();
            assert(!follow(arena.data(),0,lines));
            auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-t).count();
            auto after=sample();
            printf("%d,%u,%u,%lld,%llu\n",trial,g,g*72,(long long)ns,after-before);
        }
    }
    for(auto &e:pmu.events)close(e.fd);
}
