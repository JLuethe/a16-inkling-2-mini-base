#!/usr/bin/env bash
set -euo pipefail
d=$H/local
b=$V1/build/bin
test ! -e "$d/log/decision.err"
python3 benchmarks/spec-diagnostic.py
bash "$O/probe-guard.sh" taskset -c 0 c++ -O3 -std=c++17 -Ibenchmarks -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" "$d/spec-trace.cpp" -L"$b" -Wl,-rpath,"$b" -lllama -lggml -lggml-base -o "$d/spec-trace"
bash "$O/probe-guard.sh" env INK_SNAPSHOTS=1 LD_LIBRARY_PATH="$PWD/runtime:$b" taskset -c 6-9 uclampset -m 0 -M 340 "$d/spec-trace" Inkling-2-Mini-Base-Q4_K_M.gguf benchmarks/spec.txt >"$d/log/decision.csv" 2>"$d/log/decision.err" || { tail -4 "$d/log/decision.err";exit 1; }
tail -1 "$d/log/decision.err"
cat "$d/log/decision.csv"
