#!/bin/bash
set -euo pipefail
d=${1:?fresh directory}
mkdir "$d"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 40 taskset -c "$2" uclampset -m 0 -M 340 "${@:3}"; }
run build 0 c++ -std=c++17 -O2 -Wall -Werror benchmarks/slot-residency.cpp -o "$d/probe"
for cpu in 0 6;do
    run "cpu$cpu" "$cpu" "$d/probe"
done
