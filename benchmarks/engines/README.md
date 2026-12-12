# Accelerator measurements on the UX3607OA

Use the 12-core CPU launcher for this Inkling GGUF. The GPU added sequential read bandwidth under load. The resident expert split still roughly doubled generation time, and a GPU prompt followed by CPU generation increased time to first text at all three lengths.

These are local results for the original Inkling-2-Mini-Base-Q4_K_M GGUF, Adreno X2-90 with Mesa Turnip, external power and Balanced. Tests used the project's 90°C process guard with CPU and GPU sensors. The scheduler utilization caps below use a scale of 0–1024. Reproduction commands run from the repository root, using the same installed toolchain and local b12973 checkout (59b7165 plus the project patches) as the launcher. Use a fresh output directory for each series.

```bash
work=$(mktemp -d "$HOME/.cache/inkling-engines.XXXXXX")
out="$work/results"
mkdir "$out"
python benchmarks/engines/build.py "$work"
export INKLING_GUARD_GPU=1
```

## Phase 1 · Sustained read bandwidth

| Active readers | CPU 6–17 GB/s | Other reader GB/s | Total GB/s |
|---|---:|---:|---:|
| CPU 6–17 | 148.5 | | 148.5 |
| CPU 0–5 | | 74.3 | 74.3 |
| Adreno | | 130.4 | 130.4 |
| Both CPU groups | 124.0 | 55.9 | 179.9 |
| CPU 6–17 + Adreno | 90.9 | 99.0 | **190.0** |
| Hexagon, alone or alongside CPU | | | Unmeasured |

Each column gives the median of three trials. Totals use the simultaneous rates from each trial. CPU workers read separate 128 MiB slices with the existing benchmark's AArch64 load loop. The GPU streamed a resident 256 MiB buffer. All three eligible memory types and four load patterns were screened twice. The winning configuration used type 1 (device-local, host-visible, cached and coherent), 128 lanes and 32 four-word loads per lane. The driver verified each lane's checksum before timing. Both processes initialized their own buffers, signaled readiness, then reported completed passes over the same 550 ms window. Peak sampled temperature was 53.5°C. The two NPU devices required a permission change, so Hexagon was skipped. [Trials](results/bandwidth.csv) · [Device permissions](results/platform.txt)

```bash
python benchmarks/guard.py --require-ac "$work/bandwidth-temperature.csv" \
  uclampset -m 0 -M 640 python benchmarks/engines/bandwidth.py "$work" "$out"
```

## Phase 2 · Concurrent CPU and GPU experts

The 190 GB/s result justified an inference test. The GPU received expert IDs 0–65 of 128, close to its 52% share of concurrent bandwidth. Weights from all 24 physical layers stayed resident. One asynchronous submission per layer visit ran the Q4_K gate/up, gate activation, and Q5_0 or Q8_0 down projection. Twelve CPU workers ran the other routed experts concurrently. The down projection waited on a single GPU fence before consuming the results. Only routes, activation data and expert output crossed the boundary per visit.

A minimal dispatch with fence wait and four-byte readback took **36.1 µs median, 82.6 µs p95** over 200 warmed trials. At 48 visits the median amounts to 1.73 ms/token if fully exposed. Actual fence wait depends on how much CPU work overlaps GPU execution.

| Prompt (32 generated tokens) | CPU `--fast`, tok/s | CPU + Adreno, tok/s | Text hash matched |
|---|---:|---:|---|
| Prose | 26.51 | 14.31 | No |
| Code | 27.95 | 13.81 | Yes |
| Science | 28.72 | 13.07 | Yes |

Across 21 aligned decode steps, relative RMS logit error ranged from 1.32% to 13.16%. Every step exceeded the earlier output-head reference of 1.07 × 10⁻⁷. The worst absolute logit difference was 1.90.

One matched pair per prompt, same cap 640, same weights, alternating order. Each GPU run recorded 1,536 submissions including warmup. The short throughput trials and the independent logit audits used separate processes. The scalar quantized-weight shader and static expert assignment leave room for other implementations. The measured path misses both the speed and the accuracy target. [Throughput and hashes](results/expert.csv) · [Latency](results/latency.csv) · [Aligned logits](results/logits.csv)

```bash
python benchmarks/engines/expert-test.py "$work" "$out"
```

## Phase 3 · Warm time to first text

Models and contexts were resident. The timer started with an empty sequence and ended at the first nonempty greedy text piece. All modes used the same tokenized notebook prompt at each length, context 2,304, batch 512, microbatch 256 and 12 CPU workers on cores 6–17. The table reports individual observations, including state transfer in the handoff column. The 16-token continuation hashes matched across all completed original-weight trials at each length. [Times, hashes, graph counts and peak temperatures](results/prompt.csv) · [Guard samples](results/temperatures.csv.gz)

| Actual prompt tokens | Cap | CPU only | Stock Vulkan op offload | GPU prompt → CPU decode |
|---:|---:|---:|---:|---:|
| 384 | 640 | 4.52 s | 11.59 s | 8.16 s |
| 1,024 | 640 | 12.14 s | 26.65 s | 18.99 s |
| 2,048 | 560 | 28.26 s | 54.53 s | 38.77 s |

At cap 640 the 2,048-token CPU run stopped when the guard sampled **93.4°C**. The guard polls about every 0.2 s. Both GPU modes completed at that cap (53.36 s stock, 38.65 s handoff). The table uses the matched lower-cap runs for the long prompt.

The stock op-offload threshold applies to individual graph operations. With Vulkan registered, zero GPU layers and a minimum batch of 32, the stock scheduler still invoked Vulkan 49 times per generated token. The handoff prototype used a second context with 99 requested GPU layers for all but the final prompt token. It copied the sequence state into the CPU context and evaluated the final prompt token there. Instrumentation counted zero GPU graph executions throughout subsequent decoding. State transfer cost 36–87 ms for 79–239 MB at the reported lengths. Most of the latency gap accrued elsewhere.

The CPU backend reported SME for dense Q8 and F32, I8MM for dense Q4_0, and no compatible Q4_K KleidiAI kernel on this machine. Forcing the Q4_K attention projections into KleidiAI storage failed during graph scheduling. The pinned KleidiAI backend accepts two-dimensional MUL_MAT weights. Routed experts use three-dimensional MUL_MAT_ID, so converting their weights cannot select that backend. [Kernel selection and scheduler error](results/kleidi.txt)

Requantizing only the 48 expert tensors to Q4_0 reduced weight payloads from 16,657 to 14,227 MiB. All 656 other tensor payloads were byte-identical. With ordinary GGML CPU storage, warm first text took **4.43 / 12.31 / 28.12 s** at 384 / 1,024 / 2,048 tokens respectively. The three short continuations matched the original on this highly regular prompt. These measurements establish neither a consistent speedup nor general quality parity. [Payload verification](results/q4-verify.txt)

Packing just those Q4_0 experts in GGML's CPU_REPACK buffer gave **4.06 / 11.24 / 26.23 s**. These were 7–10% shorter first-text times than the original control. The runtime packed 13,122 MiB during model loading, outside the warm timer. All three continuation hashes still matched on the notebook prompts. On the two existing WikiText-2 samples (504 scored tokens each), perplexity rose from **10.0170 to 10.2116** and **14.0703 to 14.3143**. This is a candidate for faster warm CPU prompts when a change in model quality is acceptable. The original GGUF remains the choice for matching the original model. The generated 14.93 GB `Inkling-experts-Q4_0.gguf` is in the project directory and excluded from Git. [First sample](results/ppl-q4packed-0.log) · [Second sample](results/ppl-q4packed-1.log) · [Original sample definitions and scores](../ceiling/README.md)

```bash
python benchmarks/engines/prompt-test.py "$work" "$out" \
  cpu:384:640 threshold:384:640 handoff:384:640 \
  cpu:1024:640 threshold:1024:640 handoff:1024:640 \
  cpu:2048:560 threshold:2048:560 handoff:2048:560
bash benchmarks/engines/q4-test.sh "$work" "$out"
ENGINE_MODEL="$work/Inkling-experts-Q4_0.gguf" python benchmarks/engines/prompt-test.py "$work" "$out" \
  q4packed:384:640 q4packed:1024:640 q4packed:2048:560
# Use the two wiki-*.txt excerpts described in benchmarks/ceiling/README.md.
bash benchmarks/engines/quality.sh "$work" "$out" /tmp/inkling-ceiling
```

## Phase 4 · Other engines and drivers

| Path | Engineering estimate for one experienced developer | Expected payoff on this laptop |
|---|---|---|
| ik_llama.cpp | Several days to a few weeks for the architecture, loader, state handling, and parity tests | Most plausible CPU candidate. A benefit depends on faster ARM routed kernels or a more compact weight format. The current expert multiplies are already near the measured CPU streaming rate. |
| MLC-LLM | Several weeks for a first validated Vulkan port and tuning | Custom attention, short convolutions, loop state and expert dispatch need implementation. Faster prefill would require better Adreno kernels than the measured llama.cpp path. |
| Qualcomm QNN/Genie | Several weeks or longer, dependent on Linux target and SDK support | Targeted HTP graphs would need quantization, partitioning, memory-fit and correctness work. Throughput gain is currently unquantified. |

These are planning estimates. None of these engines ran Inkling in this phase. [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) · [MLC model definition](https://llm.mlc.ai/docs/compilation/define_new_models.html) · [MLC deployment backends](https://llm.mlc.ai/docs/deploy/cli.html) · [Qualcomm QNN Linux tutorial](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/qnn_tutorial_linux_host_linux_target.html)

The earlier NPU trials used llama.cpp's Hexagon backend. Dense offload reached 5.36 tok/s with changed text, and a combined GPU/NPU run produced garbled text. The pinned HTP code defaults to a 3.125 GiB virtual-memory budget on architecture 75 and newer, checks cumulative buffer sizes before submitting an op batch, and contains a separate runtime mapping probe. The actual firmware mapping limit and the first divergent operation on this laptop are unknown. Before investing in a port, a permission-approved test would need to measure concurrent read bandwidth and identify the first divergence by comparing identical CPU and HTP inputs and intermediate tensors. [Prior device runs](../../README.md) · [Platform probe](results/platform.txt)

OpenCL's loader returned `CL_PLATFORM_NOT_FOUND_KHR` with zero platforms both under the default environment and with process-local `RUSTICL_ENABLE=freedreno`. No vendor ICD was registered in the standard locations and `clinfo` was absent. The installed Turnip Vulkan driver works. The current setup exposes no OpenCL platform to run llama.cpp on. [Local Vulkan device](results/vulkan.txt) · [Mesa Rusticl documentation](https://docs.mesa3d.org/rusticl.html)

```bash
python benchmarks/engines/platform.py
tree="$HOME/local-ai/qwen4-cpu/llama-tuned/ggml/src"
rg -n 'HTP_OP_MAX_VMEM_DEFAULT|ggml_hexagon_measure_max_vmem|extra_vmem \+ b_vmem' "$tree/ggml-hexagon"
rg -n 'op->op != GGML_OP_MUL_MAT|ctx.kernels_q4k == nullptr' "$tree/ggml-cpu/kleidiai/kleidiai.cpp"
```
