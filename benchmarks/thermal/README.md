# Fast-mode thermal validation

In the original 2,048-token CPU run at cap 640, consecutive samples rose from **80.2 to 84.9 to 93.4°C**. The final rise was 8.5°C in 202 ms, about 42°C/s averaged over that interval. The old guard first saw the cutoff 3.4°C above 90°C. At cap 560 a separate run peaked at 85.3°C. Its largest adjacent-sample rise was 17.4°C in 203 ms, from 57.1 to 74.5°C. These are changes in the maximum across sensors. The exact crossing time and temperature between samples are unknown. [Original CPU and GPU sensor CSVs](../engines/results/temperatures.csv.gz)

An 85°C throttle would have missed the original jump. Both fast launcher paths now request a 50 ms polling interval and lower the CPU utilization cap at the first sample at or above **78°C**. The guard stops the model process briefly, applies cap 560 to all its threads and resumes it. The cap stays at 560 for the rest of that CLI or server session. New threads inherit the lower cap. A sample at 90°C triggers a process-group kill before writing the final sample to disk. The fast guard also stops if AC power disconnects. The change affects the workload's CPU scheduling. Firmware, fan controls and kernel thermal trips retain their existing settings. [Guard](../guard.py) · [Linux scheduler documentation](https://docs.kernel.org/scheduler/sched-util-clamp.html)

| 2,048-token prompt, original GGUF, AC and Balanced | First throttle sample | Peak sampled CPU/GPU | Result |
|---|---:|---:|---|
| Validation | 80.6°C | **80.6°C** | Completed, 16-token continuation matched |
| Repeat | 79.1°C | **86.1°C** | Completed, same hash |

Both runs started at cap 640. The test used the same deterministic notebook prompt, 12 cores, batch 512, microbatch 256 and 2,304-token context as the original long-prompt comparison. The extra context accommodates all 2,048 input tokens plus the continuation. The first run logged 592 samples and the repeat logged 494. The real sampling interval was about 57 ms at the median and up to 258 ms including OS scheduling, sensor reads and logging. These peaks describe the two observed runs. [First trace](prompt-2048.csv) · [Repeat trace](prompt-2048-repeat.csv) · [Original control hash](../engines/results/prompt.csv)

To reproduce from the project root on external power and Balanced, build the existing prompt harness and run it through the launcher's fast guard. Use a fresh log path for each run.

```bash
work=$(mktemp -d "$HOME/.cache/inkling-thermal.XXXXXX")
python benchmarks/engines/build.py "$work"
test "$(powerprofilesctl get)" = balanced || exit 1
PYTHONPATH=benchmarks/engines python -c 'from bandwidth import cool; cool()'
INKLING_GUARD_GPU=1 LD_LIBRARY_PATH="$PWD/runtime:$HOME/local-ai/qwen4-cpu/llama-tuned/build/bin" \
  uclampset -m 0 -M 640 python benchmarks/guard.py --fast-thermal "$work/temperature.csv" \
  taskset -c 6-17 "$work/prompt" cpu 2048 "$PWD/Inkling-2-Mini-Base-Q4_K_M.gguf" > "$work/result.txt"
python -c 'import hashlib,sys; print(hashlib.sha256(bytes.fromhex(open(sys.argv[1]).read().split()[-1])).hexdigest())' "$work/result.txt"
```

Expected continuation SHA-256 is `0f88be684a0f92058f8696b24cbd5decc5299c1faadc420bbd61dd58651a991f`.
