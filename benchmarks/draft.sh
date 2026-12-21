#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
for m in "$H/local/models/"{Llama-3.2-1B-Instruct-Q4_0,qwen2.5-1.5b-instruct-q4_k_m}.gguf; do
    d="$H/local/log/$(basename "$m").draft"
    test ! -e "$d.json"
    python3 "$H/scripts/guard.py" --stop-c 68 --growth-gib 1 --seconds 90 -- taskset -c 0-3 uclampset -m 0 -M 380 "$V1/build/bin/llama-bench" -m "$m" -ngl 0 -t 4 -n 16 -p 0 -r 3 -o json -v >"$d.json" 2>"$d.err" || { tail -3 "$d.err";exit 1; }
    grep 'n_vocab ' "$d.err"|head -1
    grep samples_ts "$d.json"
    tail -1 "$d.err"
done
