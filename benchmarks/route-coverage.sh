#!/bin/bash
set -euo pipefail
d=${1:?fresh absolute directory}
mkdir "$d"
b=$V1/build/bin
git -C "$V1/llama.cpp" apply --check "$PWD/benchmarks/general.patch"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 45 taskset -c 0-1 uclampset -m 0 -M 340 "${@:2}"; }
run generate env INK_GENERAL_HEADER="$d/general.h" python3 benchmarks/general-route.py
run module-build env INK_GENERAL_HEADER="$d/general.h" INK_PRIVATE_BUILD="$d/module" python3 benchmarks/build-backend.py --general
run build c++ -O2 -std=c++17 -I"$V1/llama.cpp/ggml/include" benchmarks/general.cpp -L"$b" -Wl,-rpath,"$b" -lggml -lggml-cpu -lggml-base -o "$d/ops"
run base env LD_LIBRARY_PATH="$d/module:$b" "$d/ops"
test "$(grep -c '^direct_id_entered' "$d/base/log")" = 896
cmp "$d/base/out" benchmarks/general.csv
run extra env LD_LIBRARY_PATH="$d/module:$b" "$d/ops" --extra
test "$(grep -c '^direct_id_entered' "$d/extra/log")" = 64
test "$(wc -l < "$d/extra/out")" = 193
