#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
ulimit -f 32768
d=$H/local/log/ink-$1
b=$V1/build/bin
test "$(df -B1 --output=avail .|tail -1)" -gt $((20*1024**3+256*1024**2))
run(){ python3 "$H/scripts/guard.py" --stop-c 65 --seconds 450 --growth-gib 0 -- "$@"; }
if [[ $1 == build ]];then
    run taskset -c 0 c++ -O3 -std=c++17 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" benchmarks/route-test.cpp -L"$b" -Wl,-rpath,"$b" -lllama -lggml -lggml-base -o "$H/local/ink-suite"
    exit
fi
test ! -e "$d.err"
run env LD_LIBRARY_PATH="$PWD/runtime/${ROUTE_BUILD:-route}:$b" INK_THREADS="$2" taskset -c "$3" uclampset -m 0 -M 340 "$H/local/ink-suite" "${6:-Inkling-2-Mini-Base-Q4_K_M.gguf}" "$4" "$5" >"$d.csv" 2>"$d.err" || { tail -5 "$d.err";exit 1; }
grep '^inkling_route' "$d.err"
tail -1 "$d.err"
tail -2 "$d.csv"
touch "$d.ok"
