"""Measure a fixed raw completion using the configured CPU backend."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path.home() / "local-ai/qwen4-cpu"
LIB = RUNTIME / "llama-tuned/build/bin"
CLI = RUNTIME / "accel-research/linux-arm64-snapdragon/llama-b12973/bin/llama-completion"
PROMPTS = {
    "prose": "Every Saturday morning at the library, the two staff members have a routine for handling book returns. First,",
    "code": "def merge_sorted(left, right):\n    \"\"\"Merge two sorted lists into a new sorted list.\"\"\"\n    result = []\n",
    "science": "The difference between a lunar eclipse and a solar eclipse is that",
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--prompt", choices=PROMPTS, default="prose")
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "Inkling-2-Mini-Base-Q4_K_M.gguf")
    parser.add_argument("--no-mmap", action="store_true")
    parser.add_argument("--preload", type=Path, help="load an experimental hook in the model process")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--cap", type=int, choices=(560, 640), default=560)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.label):
        parser.error("use a simple run label")
    out = ROOT / "benchmarks/runs" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ-") + args.label)
    out.mkdir(parents=True)
    env = dict(os.environ, LD_LIBRARY_PATH=f"{args.lib.resolve()}:{LIB}" if args.lib else str(LIB))
    cmd = ["uclampset", "-m", "0", "-M", str(args.cap), "taskset", "-c", "6-17", str(CLI),
           "-m", str(args.model.resolve()), "--offline", "--device", "none",
           "-ngl", "0", "--no-repack", "-t", str(args.threads), "-tb", "12",
           "--cpu-range", "6-17", "--cpu-strict", "1", "--cpu-range-batch", "6-17",
           "--cpu-strict-batch", "1", "-c", "2048", "-n", str(args.tokens),
           "--no-conversation", "--no-display-prompt", "--temp", "0", "--seed", "42",
           "--ignore-eos", "--perf", "-p", PROMPTS[args.prompt]]
    if args.no_mmap:
        cmd.extend(["--load-mode", "none"])
    if args.preload:
        cli_index = cmd.index(str(CLI))
        cmd[cli_index:cli_index] = ["env", f"LD_PRELOAD={args.preload.resolve()}"]
    start = time.monotonic()
    guard_args = ["--require-ac"] if args.cap == 640 else []
    if args.cap == 640 and subprocess.check_output(["powerprofilesctl", "get"], text=True).strip() != "balanced":
        parser.error("the higher cap is tested on Balanced")
    with (out/"output.txt").open("wb") as stdout, (out/"timing.log").open("wb") as stderr:
        proc = subprocess.run([sys.executable, str(ROOT/"benchmarks/guard.py"), *guard_args,
                               str(out/"temperature.csv"), *cmd], stdout=stdout, stderr=stderr, env=env)
    log = (out/"timing.log").read_text(errors="replace")
    rates = dict(re.findall(r"common_perf_print:\s+(prompt eval|eval) time =[^\n]+?([\d.]+) tokens per second", log))
    with (out/"temperature.csv").open() as f:
        temperature_field = "peak_cpu_gpu_c" if env.get("INKLING_GUARD_GPU") == "1" else "peak_cpu_c"
        temps = [float(row[temperature_field]) for row in csv.DictReader(f)]
    result = dict(label=args.label, prompt=args.prompt, status=proc.returncode,
                  wall_seconds=round(time.monotonic()-start, 2), tokens_per_s=rates,
                  command=cmd, library=env["LD_LIBRARY_PATH"],
                  output_sha256=hashlib.sha256((out/"output.txt").read_bytes()).hexdigest())
    result[temperature_field] = max(temps, default=None)
    (out/"result.json").write_text(json.dumps(result, indent=2)+"\n")
    print(args.label, rates, result[temperature_field], proc.returncode, flush=True)
    return proc.returncode or (0 if "eval" in rates else 1)

if __name__ == "__main__":
    sys.exit(main())
