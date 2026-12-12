#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
work="$(realpath "$1")"
out="$(realpath "$2")"
samples="$(realpath "$3")"
test "$(powerprofilesctl get)" = balanced
export LD_LIBRARY_PATH="$root/runtime:$HOME/local-ai/qwen4-cpu/llama-tuned/build/bin"
export INKLING_GUARD_GPU=1
bin="$HOME/local-ai/qwen4-cpu/accel-research/linux-arm64-snapdragon/llama-b12973/bin"
for half in 0 1; do
  PYTHONPATH=benchmarks/engines python -c 'from bandwidth import cool; cool()'
  python benchmarks/guard.py --require-ac "$work/ppl-$half-$(date +%s).csv" \
    uclampset -m 0 -M 560 taskset -c 6-17 env LD_PRELOAD="$work/pack-hook.so" "$bin/llama-perplexity" \
    -m "$work/Inkling-experts-Q4_0.gguf" -f "$samples/wiki-$half.txt" -c 128 -b 128 -ub 64 \
    --chunks 8 --device none -ngl 0 --no-repack \
    -t 12 -tb 12 --cpu-range 6-17 --cpu-strict 1 --cpu-range-batch 6-17 --cpu-strict-batch 1 \
    --offline > "$out/ppl-q4packed-$half.log" 2>&1
done
