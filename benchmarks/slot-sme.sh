#!/bin/bash
set -euo pipefail
d=${1:?fresh directory}
b=$V1/build/bin
mkdir "$d"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 60 taskset -c 6-9 uclampset -m 0 -M 340 "${@:2}"; }
run tile clang -O3 -Wall -Werror -march=armv9-a+sme -ffp-contract=off -DX2_ROUTED_Q4 -DX2_FUSED_TILE -DX2_DIRECT_INPUT -DX2_BANK_MODULE -DX2_BANK_PACKED -DX2_BANK_VECTOR -DX2_BANK_UNPACK -fPIC -c "$O/sme-k-bank.c" -o "$d/panel.o"
run build c++ -O2 -Wall -Werror -std=c++17 -I"$V1/llama.cpp/ggml/include" benchmarks/slot-sme.cpp "$d/panel.o" -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lggml -pthread -o "$d/probe"
for id in 1 4 7;do
    run "trace$id" "$d/probe" "$N/inkling-$id/out"
    grep -q 'q4_K_8x8' "$d/trace$id/log"
    awk -F, 'NR>1 && $4!=0 {exit 1} END{if(NR!=37)exit 1}' "$d/trace$id/out"
done
