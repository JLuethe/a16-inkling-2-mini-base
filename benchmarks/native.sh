#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
ulimit -f 16384
for mode in "$@"; do
    log=$H/local/log/native-$mode.err
    test ! -e "$log"
    test "$(df -B1 --output=avail .|tail -1)" -gt $((20*1024**3+256*1024**2))
    python3 "$H/scripts/guard.py" --stop-c 65 --growth-gib 0 --seconds 210 -- taskset -c 6-9 uclampset -m 0 -M 340 python3 benchmarks/native.py "$mode" 2>"$log" || { tail -8 "$log";exit 1; }
    tail -1 "$log"
done
