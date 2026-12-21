#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
b="$V1/build/bin"
d="$H/local/log"
label=spec
if [[ -n ${INK_SNAPSHOTS+x} ]];then label=spec-rollback;fi
test ! -e "$d/$label.err"
bash "$O/probe-guard.sh" taskset -c 0 c++ -O3 -std=c++17 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" benchmarks/spec.cpp -L"$b" -Wl,-rpath,"$b" -lllama -lggml -lggml-base -o "$H/local/ink-spec"
ulimit -f 32768
python3 "$H/scripts/guard.py" --stop-c 65 --growth-gib 0 --seconds 320 -- env LD_LIBRARY_PATH="$PWD/runtime:$b" taskset -c 6-9 uclampset -m 0 -M 340 "$H/local/ink-spec" Inkling-2-Mini-Base-Q4_K_M.gguf benchmarks/spec.txt >"$d/$label.csv" 2>"$d/$label.err" || { tail -4 "$d/$label.err";exit 1; }
test "$(wc -l <"$d/$label.csv")" = 13
cp "$d/$label.csv" "benchmarks/$label.csv"
tail -1 "$d/$label.err"
