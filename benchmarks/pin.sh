#!/usr/bin/env bash
set -euo pipefail
b=$V1/build/bin
d=$H/local
export LD_LIBRARY_PATH="$PWD/runtime/weighted:$b"
sed '1i#include "ggml-cpu.h"
    /auto b=llama_batch_ext_init/i\    auto params=ggml_threadpool_params_default(threads);params.strict_cpu=true;\n    for(int c:{0,1,6,7})params.cpumask[c]=true;\n    auto pool=ggml_threadpool_new(\&params);check(pool);llama_attach_threadpool(ctx,pool,pool);
    s/llama_free(ctx);/llama_detach_threadpool(ctx);llama_free(ctx);ggml_threadpool_free(pool);/
    s/r<(argc==4?2:5)/r<5/
    s/bool route=(r==1||r==4);/bool route=true; if(r==1||r==4)setenv("INK_WEIGHTED","1",1);else unsetenv("INK_WEIGHTED");/
    s/example,r,route,steps/example,r,(r==1||r==4),steps/
    s/round,route/round,weighted/
' benchmarks/route-test.cpp >"$d/pin.cpp"
bash "$O/probe-guard.sh" taskset -c 0 c++ -O3 -std=c++17 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" "$d/pin.cpp" -L"$b" -Wl,-rpath,"$b" -lllama -lggml -lggml-base -lggml-cpu -o "$d/pin"
test ! -e "$d/log/pin.err"
bash "$O/probe-guard.sh" taskset -c 0,1,6,7 uclampset -m 0 -M 340 "$d/pin" Inkling-2-Mini-Base-Q4_K_M.gguf benchmarks/long.txt 16 >"$d/log/pin.csv" 2>"$d/log/pin.err" || { tail -4 "$d/log/pin.err";exit 1; }
tail -1 "$d/log/pin.err"
grep 'inkling_route' "$d/log/pin.err"
cp "$d/log/pin.csv" benchmarks/pin.csv
cat benchmarks/pin.csv
