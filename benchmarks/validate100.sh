#!/bin/bash
set -euo pipefail
d=${1:?fresh absolute directory}
[[ $d = /* ]]
mkdir "$d"
cat benchmarks/{validation50,additional50}.txt > "$d/prompts"
test "$(sort -u "$d/prompts" |wc -l)" = 100
b=$V1/build/bin
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" "$2" 1 "$3" "${@:4}"; }
run build 2 45 taskset -c 0 uclampset -m 0 -M 340 c++ -O3 -std=c++17 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" benchmarks/route-test.cpp -L"$b" -Wl,-rpath,"$b" -lllama -lggml -lggml-base -o "$d/test"
run suite 24 420 env LD_LIBRARY_PATH="$PWD/runtime/route:$b" INK_THREADS=4 taskset -c 6-9 uclampset -m 0 -M 340 "$d/test" Inkling-2-Mini-Base-Q4_K_M.gguf "$d/prompts" 4
grep '^inkling_route' "$d/suite/log"
test "$(wc -l < "$d/suite/out")" = 201
run verify 2 30 taskset -c 0 python3 benchmarks/verify100.py "$d/suite" 100 4
