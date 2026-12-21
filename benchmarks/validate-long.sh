#!/bin/bash
set -euo pipefail
d=${1:?existing validated 100-prompt workspace}
test "$(cat "$d/verify/exit")" = 0
grep -q '^pairs 100 scores 100029000 early_stops 0$' "$d/verify/out"
test "$(wc -l < benchmarks/long-extra.txt)" = 2
bash "$H/scripts/isolated-run.sh" "$d/long" 24 1 480 env LD_LIBRARY_PATH="$PWD/runtime/route:$V1/build/bin" \
    INK_THREADS=4 taskset -c 6-9 uclampset -m 0 -M 340 "$d/test" Inkling-2-Mini-Base-Q4_K_M.gguf benchmarks/long-extra.txt 512
bash "$H/scripts/isolated-run.sh" "$d/verify-long" 2 1 30 taskset -c 0 python3 benchmarks/verify100.py "$d/long" 2 512
cat "$d/verify-long/out"
