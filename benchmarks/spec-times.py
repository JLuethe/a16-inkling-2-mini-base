"""Generate a separate instrumented target verifier, leaving spec.cpp unchanged."""
from pathlib import Path
import sys

src = Path("benchmarks/spec.cpp").read_text()


def edit(before, after):
    global src
    if src.count(before) != 1:
        raise ValueError(before)
    src = src.replace(before, after)


edit("    llama_backend_init();", """    check(!std::getenv("INK_SNAPSHOTS"));
    llama_backend_init();""")
edit('    puts("case,mode,tokens,proposed,accepted,verifier_calls,rebuilds,seconds,tok_s,exact");',
     '    puts("case,depth,call,offered,accepted,draft_ns,verify_ns,recovery_ns,step_ns,exact");')
edit("std::min(depth,left)", "std::min(depth,left-1)")
edit("        for(int mode:{0,1,2}){", """        for(int index=0;index<=6;index++){
            const int mode=index && std::getenv("INK_REVERSE") ? 7-index : index;
            struct Sample {int offered,accepted; long long draft,verify,recovery,step;};
            std::vector<Sample> samples;
            samples.reserve(64);""")
edit("int depth=mode==1?4:2,proposed=0,accepted=0,calls=0,rebuilds=0;", "int depth=mode;")
edit("            auto start=Clock::now();", """            auto ns=[](auto t, auto u){return std::chrono::duration_cast<std::chrono::nanoseconds>(u-t).count();};""")
edit("                int pos=history.size();", """                auto begin=Clock::now();
                int pos=history.size();""")
edit("                IDs draft=", """                auto propose_start=Clock::now();
                IDs draft=""")
edit("                IDs batch={token};", """                auto verify_start=Clock::now();
                IDs batch={token};""")
edit("                calls++;", "                auto verify_end=Clock::now();")
edit("                proposed+=draft.size();accepted+=good;", "                auto restore_start=Clock::now();")
edit("token=forward(history,0,false).back();rebuilds++;", "token=forward(history,0,false).back();")
edit("                if(mode==2 && !draft.empty())depth=std::clamp(depth+(good==draft.size()?1:-1),1,6);",
     """                auto end=Clock::now();
                samples.push_back({int(draft.size()),int(good),ns(propose_start,verify_start),
                    ns(verify_start,verify_end),ns(restore_start,end),ns(begin,end)});""")
start = src.index("            double sec=")
end = src.index("            fflush(stdout);",start)
edit(src[start:end], r"""            if(!mode)reference=history;
            int i=0;
            for(auto s:samples)
                printf("%d,%d,%d,%d,%d,%lld,%lld,%lld,%lld,%d\n",id,mode,++i,s.offered,
                       s.accepted,s.draft,s.verify,s.recovery,s.step,reference==history);
""")
with Path(sys.argv[1]).open("x") as f:
    f.write(src)
