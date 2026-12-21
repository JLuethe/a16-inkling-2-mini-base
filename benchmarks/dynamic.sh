#!/usr/bin/env bash
set -euo pipefail
bash "$O/probe-guard.sh" taskset -c 0 python3 benchmarks/build-backend.py --route-v2
export ROUTE_BUILD=route-v2 INK_DYNAMIC=1 INK_ORDERED=1
for n in 4 2 6 8;do
    case $n in
        2) cpus=6-7;;
        4) cpus=6-9;;
        6) cpus=6-11;;
        8) cpus=0-3,6-9;;
    esac
    bash benchmarks/validate.sh dynamic$n "$n" "$cpus" benchmarks/long.txt 32
done
INK_PREFETCH=2 bash benchmarks/validate.sh ahead4 4 6-9 benchmarks/long.txt 32
bash benchmarks/validate.sh q40dynamic 4 6-9 benchmarks/long.txt 32 Inkling-experts-Q4_0.gguf
