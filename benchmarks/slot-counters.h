// Measure userspace events on this process's existing threads only.
#pragma once
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <filesystem>

struct Counters {
    struct Sample { unsigned long long count,enabled,running; };
    struct Event { std::string name; int fd; int tid; };
    std::vector<Event> events;
    void start(){
        for(auto &entry:std::filesystem::directory_iterator("/proc/self/task")){
            int tid=std::stoi(entry.path().filename());
            for(const char *name:{"cpu_cycles","l1d_cache","l1d_cache_refill","l2d_cache","l2d_cache_refill","stall_backend_mem","bus_access"}){
                std::string file=std::string("/sys/bus/event_source/devices/armv8_pmuv3/events/")+name;
                FILE *src=fopen(file.c_str(),"r");
                unsigned code;
                assert(src && fscanf(src,"event=%x",&code)==1);
                fclose(src);
                perf_event_attr a{};
                a.size=sizeof a;
                a.type=PERF_TYPE_RAW;
                a.config=code;
                a.disabled=1;
                a.exclude_kernel=a.exclude_hv=1;
                a.read_format=PERF_FORMAT_TOTAL_TIME_ENABLED|PERF_FORMAT_TOTAL_TIME_RUNNING;
                int fd=syscall(SYS_perf_event_open,&a,tid,-1,-1,PERF_FLAG_FD_CLOEXEC);
                assert(fd>=0);
                events.push_back({name,fd,tid});
            }
        }
        for(auto &e:events)assert(ioctl(e.fd,PERF_EVENT_IOC_ENABLE,0)==0);
    }
    void finish(const char *dest){
        for(auto &e:events)assert(ioctl(e.fd,PERF_EVENT_IOC_DISABLE,0)==0);
        FILE *f=fopen(dest,"wx");
        assert(f);
        fprintf(f,"tid,event,raw,enabled_ns,running_ns\n");
        for(auto &e:events){
            Sample v;
            assert(read(e.fd,&v,sizeof v)==sizeof v);
            assert(v.enabled==v.running);
            fprintf(f,"%d,%s,%llu,%llu,%llu\n",e.tid,e.name.c_str(),v.count,v.enabled,v.running);
            close(e.fd);
        }
        assert(fclose(f)==0);
    }
};
