#!/usr/bin/env bash
# H is the HexEngine lab, V1 the b12973 runtime, N a new local results directory.
set -euo pipefail
b="$V1/build/bin"
run(){ bash "$H/scripts/isolated-run.sh" "$N/$1" "$2" 1 300 "${@:3}"; }
run generator 2 taskset -c 0 python3 benchmarks/distance.py "$N/distance.cpp"
run compiler 3 taskset -c 0 c++ -O3 -std=c++17 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" \
    "$N/distance.cpp" -L"$b" -Wl,-rpath,"$b" -lllama -lggml -lggml-base -lggml-cpu -o "$N/distance"
test -f runtime/weighted/libggml-cpu.so.1
model=Inkling-2-Mini-Base-Q4_K_M.gguf
common=(taskset -c 0,1,6,7 uclampset -m 0 -M 340 env LD_LIBRARY_PATH="$PWD/runtime/weighted:$b")
run distances 22 "${common[@]}" "$N/distance" "$model" benchmarks/distance.txt 16
grep -q inkling_route "$N/distances/log"
best=$(python3 - "$N/distances/out" <<'PY'
import csv, statistics, sys
rows=list(csv.DictReader(open(sys.argv[1])))
assert len(rows)==15 and all(int(r['changed_logits'])==0 for r in rows)
print(max([1,4,16],key=lambda d:statistics.median(float(r['tok_s']) for r in rows if int(r['mode'])==d)))
PY
)
run distance-long 22 "${common[@]}" BEST_DISTANCE="$best" "$H/local/pmu" "$N/distance-long/counters.csv" \
    "$N/distance" "$model" benchmarks/long.txt 128
grep -q inkling_route "$N/distance-long/log"
