#!/bin/bash
set -euo pipefail
d=${1:?fresh absolute directory}
bash affinity-replay.sh "$d"
echo prompt,policy,repeated,kept_worker,returning,kept_slot
for i in 4 7;do
    bash "$H/scripts/isolated-run.sh" "$d/gaps-$i" 2 1 35 taskset -c 0 uclampset -m 0 -M 340 \
        bash -ec 'set -o pipefail; for t in 1 -2; do { echo "$t"; cat "$2"; } | "$1" --returns; done' _ "$d/replay" "$N/inkling-$i/out"
    sed "s/^/$i,/" "$d/gaps-$i/out"
done
