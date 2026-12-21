#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
d=runtime/general
run(){ bash "$O/probe-guard.sh" taskset -c 0-1 "$@"; }
run python3 benchmarks/general-route.py
git -C "$V1/llama.cpp" apply --check "$PWD/benchmarks/general.patch"
run python3 benchmarks/build-backend.py --general
b=$V1/build/bin
run c++ -std=c++17 -O2 -I"$V1/llama.cpp/ggml/include" benchmarks/general.cpp -L"$b" -Wl,-rpath,"$b" -lggml -lggml-cpu -lggml-base -o "$d/ops"
export LD_LIBRARY_PATH="$PWD/$d:$b"
ldd "$d/ops"|grep -F "$PWD/$d/libggml-cpu.so.1"
run "$d/ops" >"$d/ops.csv" 2>"$d/ops.log" || { tail -4 "$d/ops.log";exit 1; }
tail -1 "$d/ops.log"
test "$(grep -c '^direct_id_entered' "$d/ops.log")" -eq 896
test "$(wc -l <"$d/ops.csv")" -eq 897
cp "$d/ops.csv" benchmarks/general.csv
