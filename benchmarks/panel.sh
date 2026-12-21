#!/usr/bin/env bash
# External lab sources H, O and b12973 checkout V1 required.
set -euo pipefail
ulimit -c 0
p="$O/.lab/panel"
b="$V1/build/bin"
m=Inkling-experts-Q4_0.gguf
run(){ python3 "$H/scripts/guard.py" --growth-gib 1 --stop-c 68 --seconds 140 -- taskset -c 0-3 uclampset -m 0 -M 380 "$@"; }
for mode in stock sme;do
    opts=()
    if [[ $mode == sme ]];then opts=(X2_SME_PANEL=1);fi
    log="$p/ink-$mode"
    test ! -e "$log.log"
    run env -u X2_SME_PANEL LD_LIBRARY_PATH="$p:$b" "${opts[@]}" "$p/greedy" "$m" "$H/local/64.ids" cpu 7 f16 <<<gq >"$log.ids" 2>"$log.log" || { tail -6 "$log.log";exit 1; }
    grep -qx done "$log.ids"
    tail -1 "$log.log"
done
cmp "$p/ink-stock.ids" "$p/ink-sme.ids"
grep '^x2_panel ' "$p/ink-sme.log"
