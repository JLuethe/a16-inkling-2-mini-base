#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
b=$V1/build/bin
d=$H/local/log
if [[ $1 == build ]];then
    bash "$O/probe-guard.sh" taskset -c 0 c++ -O3 -std=c++17 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" benchmarks/route-test.cpp -L"$b" -Wl,-rpath,"$b" -lllama -lggml -lggml-base -o "$H/local/ink-warm"
    exit
fi
case "$1" in
    km) model=Inkling-2-Mini-Base-Q4_K_M.gguf;;
    q40) model=Inkling-experts-Q4_0.gguf;;
    *) exit 2;;
esac
test ! -e "$d/$1-warm.err"
bash "$O/probe-guard.sh" env LD_LIBRARY_PATH="$PWD/runtime/route-v2:$b" INK_THREADS=4 INK_DYNAMIC=1 INK_ORDERED=1 \
    taskset -c 6-9 uclampset -m 0 -M 340 "$H/local/pmu" "$d/$1-counters.csv" "$H/local/ink-warm" "$model" \
    >"$d/$1-warm.csv" 2>"$d/$1-warm.err" || { tail -5 "$d/$1-warm.err";exit 1; }
grep '^inkling_route' "$d/$1-warm.err"
tail -1 "$d/$1-warm.err"
test "$(wc -l <"$d/$1-warm.csv")" -eq 11
cp "$d/$1-warm.csv" "$d/$1-counters.csv" benchmarks/
