#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
work="$(realpath "$1")"
out="$(realpath "$2")"
test "$(powerprofilesctl get)" = balanced
export INKLING_GUARD_GPU=1
export LD_LIBRARY_PATH="$root/runtime:$HOME/local-ai/qwen4-cpu/llama-tuned/build/bin"
bin="$HOME/local-ai/qwen4-cpu/accel-research/linux-arm64-snapdragon/llama-b12973/bin"
src="$root/Inkling-2-Mini-Base-Q4_K_M.gguf"
candidate="$work/Inkling-experts-Q4_0.gguf"
test ! -e "$candidate"
python benchmarks/engines/experts-q4.py "$src" > "$work/expert-types.txt"
python benchmarks/guard.py --require-ac "$work/quant-$(date +%s).csv" \
  uclampset -m 0 -M 560 taskset -c 6-17 "$bin/llama-quantize" --allow-requantize \
  --tensor-type-file "$work/expert-types.txt" --output-tensor-type q6_k --token-embedding-type q4_k \
  "$src" "$candidate" Q4_K_M 4 > "$work/quant.log" 2>&1
python benchmarks/guard.py --require-ac "$work/verify-$(date +%s).csv" \
  uclampset -m 0 -M 560 taskset -c 6-17 python benchmarks/engines/experts-q4.py "$src" "$candidate" > "$out/q4-verify.txt"
ENGINE_MODEL="$candidate" python benchmarks/engines/prompt-test.py "$work" "$out" \
  q4experts:384:640 q4experts:1024:640 q4experts:2048:560
