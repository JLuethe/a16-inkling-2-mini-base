# Inkling 2 Mini Base on the ASUS Zenbook A16

Work log for December 11, 2026, on the UX3607OA with Snapdragon X2 Elite Extreme, Adreno X2-90 GPU, and Hexagon NPU. **The fastest validated launcher uses the CPU.** On external power with the Balanced profile, fast mode generated a median **27.25 tokens/s** across six 160-token completions, up from **25.84 tokens/s** with the original backend and cap. Every matched pair produced identical text. [CPU measurements](benchmarks/speed-results.csv)

A follow-up on the same laptop changed twelve Q8_0 expert tensors to Q5_0. In six fresh comparisons per model, the optional `--fast-down5` mode reached **29.39 tokens/s** against **28.65** with the original weights. Two short WikiText-2 samples had nearly identical perplexity. One of three greedy prompts produced a different continuation. [Bandwidth, barrier profile, quantization, and follow-up experiments](benchmarks/ceiling/README.md)

```bash
./run-inkling --fast "On the library shelf,"
```

Use `./run-inkling "On the library shelf,"` for the optimized backend at the original cap, `--baseline` for the original backend, or `./run-inkling --fast --serve` for repeated requests to a loaded model. The launcher uses offline raw text completion, 12 workers pinned to cores 6–17, a 2,048-token context, and CPU execution for all model layers. [Launcher](run-inkling) · [Build, server, and benchmark commands](TUNING.md)

The worker trace led to an exact-output scheduling experiment. Grouping 2,324 small operations into 1,058 serial stretches removed 1,266 synchronization points and ran slightly slower on all three prompts. Parallel arithmetic fusion plus a different row assignment for the F32 loop controllers gave a 0.53% median gain in six trials with mixed results by prompt. These variants are available in a separate experimental CPU backend. [Worker trace](benchmarks/barrier/README.md) · [Scheduling experiments and reproduction](benchmarks/small-nodes/README.md)

## Setup and CPU tuning

1. **Established a local comparison.** Collected the model and launcher in the project directory. The Q4_K_M GGUF is 17,478,087,296 bytes. Three early Inkling runs generated 25.83–26.12 tokens/s. Three saved Qwen4 controls on this laptop generated 30.49–32.82 tokens/s. These are output rates for two different models. [Original timing lines](generation-timings.txt)
2. **Tested core counts, packing, and runtimes.** The 12-worker control reached 26.06 tokens/s. Trials with 6, 8, 13, or all 18 cores reached 17.81–21.25 tokens/s. Removing the CPU cap yielded 25.93 tokens/s in one completed run. Full weight repacking failed at runtime. Selective packing reached 25.12–25.81 tokens/s and changed some continuations. The native and Snapdragon CPU runtime trials reached 25.08 and 25.87 tokens/s. The launcher kept the 12-worker configuration and disabled repacking. [Configuration sweep, including prompt rates and output excerpts](inkling-benchmarks.csv)
3. **Profiled generation and built a project-local backend.** Expert matrix multiplication and the vocabulary projection accounted for much of each decode step. A prototype changing expert-row scheduling and Q4_K accumulation ran at 26.17 tokens/s against a 26.37 control. The retained patch divides single-row activation operations of at least 1,024 elements among the workers. This reached 27.44 tokens/s at the original cap in the initial prose test. The build script recompiles the affected source and links a project-local library using the existing pinned llama.cpp build at `~/local-ai/qwen4-cpu/llama-tuned`. [Patch](patches/wide-unary.patch) · [Build script and pinned revision](benchmarks/build-backend.py)
4. **Checked the approved cap increase.** The default scheduler utilization cap is 560 on a 0–1024 scale. Fast mode selects 640 and requires Balanced and external power. Two rounds of greedy prose, code, and science completions gave the 5.5% median improvement above. The best individual fast run reached 28.84 tokens/s. Longer, sustained generation remains unmeasured. [Per-run rates, hashes, and temperatures](benchmarks/speed-results.csv) · [Comparison harness](benchmarks/compare.py)
5. **Measured prompt reuse.** With the loopback server already loaded on port 8092, the first text arrived after 4.53 s for a fresh 384-token prompt and after 0.11 s on its repeat. The server reused 380 prompt tokens. Both responses produced the same 16 tokens at about 26.3 tokens/s. This improvement applies to time to first text when a prefix can be reused. [Server measurements](benchmarks/runs/20261212T025252Z-warm-server/measurements.json)

## GPU and NPU experiments

| Configuration | Observed generation | Finding |
| --- | ---: | --- |
| Stock Vulkan, full GPU offload | 13.48 tokens/s | On the 693-token prompt, GPU generation was 12.14 tokens/s and CPU generation was 22.51. |
| Stock Vulkan, partial offload | Up to 21.58 tokens/s | Moving the output projection to the GPU was the fastest stock GPU configuration tested. The CPU control was about 26 tokens/s. |
| Hexagon NPU, dense operations | 5.36 tokens/s | The short completion ran, with a different continuation from the control. |
| NPU prompt processing, CPU generation | 25.84 tokens/s on the short prompt | Output degenerated into repeated `G` characters on both short and long prompts. |
| GPU and NPU together | 4.42–4.67 tokens/s | The longer-prompt run produced a garbled continuation. |
| Custom Adreno kernel, CPU/GPU split | 23.39 prose and 24.24 code tokens/s | Matched CPU controls reached 28.93 and 28.51 respectively. Generated text matched byte for byte on both prompts. |

The stock tests used different prompt and output lengths across experiments. The configuration CSV records both lengths, prompt-processing rate, generation rate, and an output excerpt for each trial. NPU testing used temporary access to `/dev/fastrpc-cdsp` and `/dev/dma_heap/system`. After testing, both devices were verified as owned by `root:root` with mode `0600` and no user-specific ACL. [Stock accelerator results](inkling-benchmarks.csv)

The custom Vulkan shader reads Inkling's Q6_K output weights and scores 201,024 vocabulary entries from 2,304 inputs. With weights resident, the full projection took a median **5.84 ms on GPU** including submission and readback and **4.90 ms on CPU**. The relative RMS difference in scores was 1.07 × 10⁻⁷ on the test input. In real completions, the GPU computed 67,008 rows while eleven CPU workers computed the rest. This split was slower on both tested prompts, so the shader remains a reproducible experiment. [Shader, model hook, and test runner](benchmarks/adreno) · [Matched completion results and reproduction commands](TUNING.md#adreno-x2-90-output-projection)

## Concurrent accelerator and prompt benchmarks

CPU cores 6–17 and Adreno sustained **190 GB/s** together. Splitting the routed experts between them delivered **13.07–14.31 tokens/s**, compared with **26.51–28.72** on CPU alone. The CPU also delivered first text sooner at 384, 1,024 and 2,048 prompt tokens. A separate Q4_0 experiment with CPU-packed experts shortened warm first-text time by 7–10% and slightly increased perplexity on both test excerpts. Use the CPU launcher for the original model. [Four-phase report, timings, hashes and reproduction commands](benchmarks/engines/README.md)

## Reset, temperatures, and fan controls

The laptop reset abruptly during an earlier uncapped test on external power. The cause is unresolved. The CPU thermal zone inspected on this machine reported a **95°C passive trip** and a **115°C critical trip**. Those readings describe the configured Linux trip points. The project kept the system settings and implemented a **90°C workload cutoff** in the launcher. The fan interface exposed two speed readings and no manual speed control. Fan control stayed with the firmware.

The guard polls about every 0.2 s, flushes temperature and CPU-clock samples to disk, and terminates the benchmark process group at the cutoff. Fast mode also checks external power. The Adreno completion tests monitored GPU and CPU sensors together. The highest sample in the back-to-back CPU comparisons was **88.8°C**. The highest across the four custom GPU comparison runs was **73.3°C**. A polling guard depends on the OS remaining responsive, and the runs establish short-completion performance only. [Guard](benchmarks/guard.py) · [Guard tests](benchmarks/test_guard.py) · [Per-run logs and generated text](benchmarks/runs)

## Repository and local dependencies

The project uses a local Git repository on `main`. Source, scripts, measurements, and these notes belong in version control. The GGUF weights and compiled `runtime/` library are ignored. Rebuilding on this laptop uses the existing local llama.cpp checkout and build products. The Adreno experiment additionally uses the Vulkan headers and local host helper identified in its test script. Benchmark directory names use UTC. [Ignore rules](.gitignore) · [CPU build](benchmarks/build-backend.py) · [Adreno build](benchmarks/adreno/test-head)
