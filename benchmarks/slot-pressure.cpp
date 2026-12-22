// Use a single perf group so all event windows bracket the same dependent loads.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

constexpr unsigned lines=1152;
struct alignas(64) Link { unsigned next; };
static void walk(const Link *base,unsigned from){
    unsigned p=from;
    for(unsigned j=0;j<lines;j++)p=base[p].next;
    asm volatile("" : "+r"(p) : : "memory");
    assert(p==from);
}
struct Group {
    std::vector<int> files;
    Group(){
        for(auto name:{"cpu_cycles","l1d_cache_refill","l2d_cache_refill","l2d_cache_lmiss_rd","l2d_cache_allocate","bus_access"}){
            std::string f=std::string("/sys/bus/event_source/devices/armv8_pmuv3/events/")+name;
            FILE *src=fopen(f.c_str(),"r");
            unsigned code=0;
            assert(src && fscanf(src,"event=%x",&code)==1);
            fclose(src);
            perf_event_attr a{};
            a.size=sizeof a;
            a.type=PERF_TYPE_RAW;
            a.config=code;
            a.disabled=files.empty();
            a.exclude_kernel=a.exclude_hv=1;
            a.read_format=PERF_FORMAT_GROUP|PERF_FORMAT_TOTAL_TIME_ENABLED|PERF_FORMAT_TOTAL_TIME_RUNNING;
            int fd=syscall(SYS_perf_event_open,&a,0,-1,files.empty()?-1:files.front(),PERF_FLAG_FD_CLOEXEC);
            assert(fd>=0);
            files.push_back(fd);
        }
    }
    void begin(){
        assert(!ioctl(files[0],PERF_EVENT_IOC_RESET,PERF_IOC_FLAG_GROUP));
        assert(!ioctl(files[0],PERF_EVENT_IOC_ENABLE,PERF_IOC_FLAG_GROUP));
    }
    void end(){
        unsigned long long a[9];
        assert(read(files[0],a,sizeof a)==sizeof a && a[0]==6 && a[1]==a[2] && a[2]);
        for(int j=3;j<9;j++)printf(",%llu",a[j]);
        puts("");
    }
    ~Group(){for(int fd:files)close(fd);}
};
int main(){
    Group g;
    std::vector<Link> data(lines*1025);
    std::mt19937 rng(1341);
    std::vector<unsigned> order(lines);
    std::iota(order.begin(),order.end(),0);
    for(unsigned i=0;i<1025;i++){
        std::shuffle(order.begin(),order.end(),rng);
        for(unsigned j=0;j<lines;j++)data[i*lines+order[j]].next=i*lines+order[(j+1)%lines];
    }
    std::vector<unsigned> gaps{0,1,4,16,32,64,128,192,256,384,512,768,1024};
    puts("trial,gap,pass,ns,cycles,l1_refill,l2_refill,l2_miss_read,l2_allocate,bus");
    for(int trial=0;trial<21;trial++){
        std::shuffle(gaps.begin(),gaps.end(),rng);
        for(unsigned gap:gaps){
            walk(data.data(),0);
            for(unsigned i=1;i<=gap;i++)walk(data.data(),i*lines);
            for(int pass=0;pass<2;pass++){
                printf("%d,%u,%d,",trial,gap,pass);
                g.begin();
                auto t=std::chrono::steady_clock::now();
                walk(data.data(),0);
                auto end=std::chrono::steady_clock::now();
                auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(end-t).count();
                // Store the time only after the counter window.
                assert(!ioctl(g.files[0],PERF_EVENT_IOC_DISABLE,PERF_IOC_FLAG_GROUP));
                printf("%lld",(long long)ns);
                g.end();
            }
        }
    }
}
