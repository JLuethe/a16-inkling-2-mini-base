#!/usr/bin/env bash
set -euo pipefail
b="$V1/build/bin"
run(){ python3 "$H/scripts/guard.py" --stop-c 68 --growth-gib 1 --seconds 40 -- taskset -c 0 "$@"; }
run c++ -std=c++17 -O2 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" benchmarks/lookup.cpp -L"$b" -Wl,-rpath,"$b" -lllama -o "$H/local/lookup"
run "$H/local/lookup" Inkling-2-Mini-Base-Q4_K_M.gguf benchmarks/runs/*/output.txt
