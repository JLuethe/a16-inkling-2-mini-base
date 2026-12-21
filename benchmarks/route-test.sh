#!/usr/bin/env bash
set -euo pipefail
d="$H/local"
b="$V1/build/bin"
run(){ bash "$O/probe-guard.sh" "$@"; }
run taskset -c 0 c++ -O3 -std=c++17 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" benchmarks/route-test.cpp -L"$b" -Wl,-rpath,"$b" -lllama -lggml -lggml-base -o "$d/ink-route"
test ! -e "$d/log/$1.route"
run env LD_LIBRARY_PATH="$PWD/runtime/${ROUTE_BUILD:-route}:$b" taskset -c "${INK_CORES:-0-3}" uclampset -m 0 -M 380 "$d/ink-route" "$2" >"$d/log/$1.route" 2>"$d/log/$1.route.err" || { tail -5 "$d/log/$1.route.err";exit 1; }
grep '^inkling_route' "$d/log/$1.route.err"
tail -1 "$d/log/$1.route.err"
cat "$d/log/$1.route"
