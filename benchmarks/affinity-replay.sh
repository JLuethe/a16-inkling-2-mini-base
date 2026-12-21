#!/bin/bash
set -euo pipefail
d=${1:?fresh absolute directory}
mkdir "$d"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 35 taskset -c 0 uclampset -m 0 -M 340 "${@:2}"; }
run build c++ -std=c++17 -O2 -Wall -Werror affinity-replay.cpp -o "$d/replay"
for i in 4 7;do
    src="$N/inkling-$i"
    test "$(cat "$src/exit")" = 0
    run "test-$i" bash -ec 'set -o pipefail; for t in -1 0 1 3 5;do { echo "$t"; cat "$2"; } | "$1";done' _ "$d/replay" "$src/out"
    test "$(wc -l < "$d/test-$i/out")" = 5
done
