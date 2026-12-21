"""Generate a strictly pinned routing sweep from the common logit checker."""
from pathlib import Path
import sys

src = Path('benchmarks/route-test.cpp').read_text()
src = '#include "ggml-cpu.h"\n' + src
src = src.replace('auto b=llama_batch_ext_init(ctx);', '''auto params=ggml_threadpool_params_default(threads);
    params.strict_cpu=true;
    check(threads==4);
    for(int c:{0,1,6,7})params.cpumask[c]=true;
    auto pool=ggml_threadpool_new(&params);check(pool);
    llama_attach_threadpool(ctx,pool,pool);
    auto b=llama_batch_ext_init(ctx);''')
src = src.replace('llama_free(ctx);', 'llama_detach_threadpool(ctx);llama_free(ctx);ggml_threadpool_free(pool);')
start = src.index('        for(int r=0;')
stop = src.index('            if(route)', start)
src = src[:start]+'''        // -3 generic, -2 dynamic, -1 equal. Nonnegative = weighted + distance.
        const int best=getenv("BEST_DISTANCE")?std::atoi(getenv("BEST_DISTANCE")):0;
        check(best==0 || best==1 || best==4 || best==16);
        std::vector<int> modes={-3,-3,-2,-1,0,1,4,16,16,4,1,0,-1,-2,-3};
        if(best)modes={-3,-3,0,best,best,0,-3};
        for(int r=0;r<int(modes.size());r++){
            int mode=modes[r];
            bool route=mode!=-3;
            if(mode>=0)setenv("INK_WEIGHTED","1",1);else unsetenv("INK_WEIGHTED");
            if(mode==-2)setenv("INK_DYNAMIC","1",1);else unsetenv("INK_DYNAMIC");
            setenv("INK_PREFETCH",std::to_string(std::max(0,mode)).c_str(),1);
''' + src[stop:]
src = src.replace('example,r,route,steps','example,r,mode,steps').replace('round,route','round,mode')
assert 'example,r,mode,steps' in src and 'llama_detach_threadpool' in src
Path(sys.argv[1]).write_text(src)
