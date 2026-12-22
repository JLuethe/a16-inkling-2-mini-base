#!/bin/bash
set -euo pipefail
d=${1:?fresh absolute directory}
mkdir "$d"
b=$V1/build/bin
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 45 taskset -c 0,1,6,7 uclampset -m 0 -M 340 "${@:2}"; }
run generate python3 benchmarks/slot-route.py "$d/slot.h"
run module-build env INK_GENERAL_HEADER="$d/slot.h" INK_PRIVATE_BUILD="$d/module" python3 benchmarks/build-backend.py --general
run build c++ -O2 -std=c++17 -I"$V1/llama.cpp/ggml/include" benchmarks/slot-graph.cpp -L"$b" -Wl,-rpath,"$b" -lggml -lggml-cpu -lggml-base -o "$d/ops"
for i in 4 7;do test "$(cat "$N/inkling-$i/exit")" = 0; done
run test env LD_LIBRARY_PATH="$d/module:$b" "$d/ops" "$N/inkling-4/out" "$N/inkling-7/out"
test "$(grep -c '^slot_route' "$d/test/log")" = 1152
test "$(wc -l < "$d/test/out")" = 17
