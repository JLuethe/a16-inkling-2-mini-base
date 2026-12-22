#!/bin/bash
set -euo pipefail
d=${1:?fresh directory}
b=$V1/build/bin
bash benchmarks/slot-graph.sh "$d"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 40 taskset -c 0,1,6,7 uclampset -m 0 -M 340 "${@:2}"; }
run build-test c++ -std=c++17 -O2 -I"$V1/llama.cpp/ggml/include" benchmarks/slot-profile.cpp -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lggml -o "$d/profile"
for policy in 0 1 2 3 4 5 6;do
    run "check-$policy" env LD_LIBRARY_PATH="$d/module:$b" "$d/profile" "$N/inkling-7/out" "$policy" check
done
for label in a0 a1 a2 a3 a4 a5 a6 b6 b5 b4 b3 b2 b1 b0;do
    run "$label" env LD_LIBRARY_PATH="$d/module:$b" "$d/profile" "$N/inkling-7/out" "${label:1}" "$d/$label/pmu.csv"
done
