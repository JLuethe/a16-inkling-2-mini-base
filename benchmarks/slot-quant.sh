#!/bin/bash
set -euo pipefail
d=${1:?fresh directory}
b=$V1/build/bin
bash benchmarks/slot-graph.sh "$d"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 40 taskset -c 0,1,6,7 uclampset -m 0 -M 340 "${@:2}"; }
run build-test c++ -std=c++17 -O2 -I"$V1/llama.cpp/ggml/include" benchmarks/slot-profile.cpp -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lggml -o "$d/profile"
for q in q40 q4k;do
    flags=()
    if [[ $q == q40 ]];then flags+=(SLOT_Q40=1);fi
    mkdir "$d/$q"
    for policy in 0 3;do
        run "$q/check-$policy" env LD_LIBRARY_PATH="$d/module:$b" "${flags[@]}" "$d/profile" "$N/inkling-7/out" "$policy" check
    done
    for label in a7 a0 a3 b3 b0 b7;do
        run "$q/$label" env LD_LIBRARY_PATH="$d/module:$b" "${flags[@]}" "$d/profile" "$N/inkling-7/out" "${label:1}" "$d/$q/$label/pmu.csv"
    done
done
