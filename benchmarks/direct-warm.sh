#!/bin/bash
set -euo pipefail
d=${1:?fresh absolute directory}
b=$V1/build/bin
bash benchmarks/route-coverage.sh "$d"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 60 taskset -c 6-9 uclampset -m 0 -M 340 "${@:2}"; }
grep -q 'direct_id_entered' "$d/general.h"
sed '/direct_id_entered/d' "$d/general.h" >"$d/quiet.h"
run quiet-build env INK_GENERAL_HEADER="$d/quiet.h" INK_PRIVATE_BUILD="$d/quiet" python3 benchmarks/build-backend.py --general
run compile c++ -Wall -Werror -O2 -std=c++17 -I"$V1/llama.cpp/ggml/include" benchmarks/direct-warm.cpp -L"$b" -Wl,-rpath,"$b" -lggml -lggml-cpu -lggml-base -o "$d/bench"
run instrumented env LD_LIBRARY_PATH="$d/module:$b" "$d/bench" "$N/inkling-7/out"
test "$(grep -c '^direct_id_entered' "$d/instrumented/log")" = 5616
run warm env LD_LIBRARY_PATH="$d/quiet:$b" "$d/bench" "$N/inkling-7/out"
test "$(wc -l < "$d/warm/out")" = 49
for mode in four one;do
    flags=(LAB_PIN_WORKERS=1)
    if [[ $mode == one ]];then flags+=(LAB_ONE_WORKER=1);fi
    run "$mode" env "${flags[@]}" LD_LIBRARY_PATH="$d/quiet:$b" "$d/bench" "$N/inkling-7/out"
    test "$(wc -l < "$d/$mode/out")" = 49
done
for mode in one four;do
    flags=(LAB_PIN_WORKERS=1)
    if [[ $mode == one ]];then flags+=(LAB_ONE_WORKER=1);fi
    run "repeat-$mode" env "${flags[@]}" LD_LIBRARY_PATH="$d/quiet:$b" "$d/bench" "$N/inkling-7/out"
    test "$(wc -l < "$d/repeat-$mode/out")" = 49
done
