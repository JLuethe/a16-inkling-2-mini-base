# Inkling 2 Mini Base on the ASUS Zenbook A16

**Use the 12-core CPU launcher for generation. For repeated prompts, run `./run-inkling --fast --serve` and reuse the prompt prefix.** On a warm server, repeating a 384-token prompt reduced time to first text from 4.53 s to 0.11 s and produced the same 16 tokens. [Server results](benchmarks/runs/20261212T025252Z-warm-server/measurements.json) · [Request example](TUNING.md)

Generation is near this Snapdragon X2 Elite Extreme's **CPU weight-read bandwidth limit** in the large matrix multiplies. They sustained 134–138 GB/s against 146 GB/s in the original sequential-read test. Small graph operations consume additional time. The runtime is llama.cpp `b12973` with three pinned upstream patches; `./setup-runtime.sh` recreates it. The GGUF weights are obtained separately. [CPU trace](benchmarks/barrier/README.md) · [Runtime patches](patches/llama.cpp/README.md) · [Build instructions](TUNING.md#reproducing-a-cpu-comparison)

```bash
./run-inkling --fast "On the library shelf,"
./run-inkling --fast --serve
```

`--fast` uses the original Q4_K_M model on AC and Balanced. `--fast-down5` selects the optional Q5_0 expert-down copy. Omitting the flags uses the tuned backend at cap 560. `--baseline` uses the original CPU backend. The server listens on loopback port 8092. Both fast paths start at cap 640 and drop to 560 for the rest of the session when a CPU sensor reaches 78°C. The workload stop remains 90°C. [Guard validation](benchmarks/thermal/README.md)

## What we tried and what worked

Rates below measure generated tokens per second unless the row specifies first-text latency. Each comparison uses its own control. Output matches refer to the tested completions.

| Experiment | Measured result | Output matched? | Decision |
|---|---|---|---|
| Core counts, CPU runtimes, uncapping, polling and weight packing | 12-core control 26.06. Other core counts 17.81–21.25. Alternate runtimes and selective packing 25.08–25.87. Full repack failed. | Mixed or unverified | Keep cores 6–17 and ordinary weight storage. [Sweep](inkling-benchmarks.csv) |
| Wide single-row CPU activations and cap 640 | Median 25.84 → **27.25** (+5.5%). Earlier expert-row/dot changes gave 26.17 vs 26.37. | Fast mode matched all six pairs | Ship the wide activation patch. [CPU trials](benchmarks/speed-results.csv) |
| Warm server with prompt reuse | **4.53 → 0.11 s** to first text, 380 tokens reused | Yes | Use for repeated prefixes. [Measurements](benchmarks/runs/20261212T025252Z-warm-server/measurements.json) |
| Barrier tracing, grouping small nodes, fusion and controller row splitting | Grouping was neutral or slower. Combined fusion and row splitting gained 0.53% median. | Greedy text matched | Keep as experiments. [Scheduling results](benchmarks/small-nodes/README.md) |
| Q5_0 expert-down weights | Median **28.65 → 29.39** (+2.6%). Two short perplexity samples nearly tied. | 2 of 3 prompts | Offer `--fast-down5`. [Quality and speed](benchmarks/ceiling/README.md) |
| Huge pages and anonymous loading | 28.70 default vs 28.24–28.91 | Not independently audited here | Keep default mmap. [Memory trials](benchmarks/ceiling/README.md) |
| N-gram lookup and one-loop speculative decoding | N-gram roughly tied. One-loop draft fell to 10.47 prose and 18.99 code. | N-gram both, draft code only | Keep ordinary decoding. [Speculation](benchmarks/ceiling/README.md) |
| Stock Vulkan, Hexagon and combined offload | Stock GPU up to 21.58. NPU dense 5.36. GPU + NPU 4.42–4.67. NPU prefill produced repeated characters. | NPU and combined runs diverged | Keep CPU inference. [Device sweep](inkling-benchmarks.csv) |
| Adreno output head and parallel experts | CPU + GPU streamed 190 GB/s. Split head 23–24 vs 28–29 on CPU. Split experts 13–14 vs 27–29. | Head both, experts 2 of 3 | Keep both prototypes experimental. [Head](TUNING.md#adreno-x2-90-output-projection) · [Experts](benchmarks/engines/README.md) |
| GPU prompt processing and CPU handoff | CPU first text 4.52 / 12.14 / 28.26 s at 384 / 1,024 / 2,048 tokens. Both Vulkan paths were slower at every length. | All completed pairs | Keep CPU prompt processing. [Prompt trials](benchmarks/engines/README.md) |
| KleidiAI and packed Q4_0 experts | No compatible Q4_K KleidiAI kernel. CPU-packed Q4_0 shortened warm first-text time 7–10%. Perplexity rose on both samples. | Three short notebook continuations | Document only. [Kernels and quality](benchmarks/engines/README.md) |

For substantially higher generation speed, lower-bit experts would reduce bytes read per token at a potential quality cost. A smaller model would also reduce the weight traffic. Neither option was tested in this wrap-up.

## License

The scripts, patches, notes and measurements in this repository are released under the [MIT License](LICENSE). The files in [`patches/llama.cpp/`](patches/llama.cpp/README.md) are upstream llama.cpp contributions under llama.cpp's MIT license. The Inkling 2 Mini Base weights are not included. They are licensed separately under Apache-2.0.
