# Inkling CPU tuning plan

1. Keep the current model and Balanced profile. Use the original cap of 560 for controls and the approved 640 cap for the fast trial. Before each benchmark, check the CPU sensors. While it runs, log the hottest CPU reading and frequency to disk and stop the workload at 90°C.
2. Establish a baseline with a fixed text completion. Use the earlier CPU profile to prioritize expert matrix multiplication and the output projection, then compare timing with the same weights and sampling settings.
3. Compare promising changes in alternating order on prose and code. Check the generated output, prompt processing, and generation speed. Record the first-token or startup improvement separately if reusing a loaded model helps.
4. Put repeatable improvements behind the normal launcher or a documented opt-in mode. Retain the previous CPU path as a control.

## Measured results

On December 11, 2026 the Zenbook A16 ran on external power with the Balanced profile. The experiment used the existing Q4_K_M weights, 12 CPU workers on cores 6–17, a 2,048-token context and offline raw text completion. The decode measurement excludes startup and prompt processing.

| 160-token completion | Original launcher, two runs (tok/s) | Fast mode, two runs (tok/s) |
|---|---|---|
| Library prose | 26.24, 24.93 | 28.84, 26.97 |
| Python function | 25.81, 25.86 | 27.61, 27.52 |
| Science explanation | 24.90, 25.94 | 26.44, 26.26 |
| Median across all six | **25.84** | **27.25** |

The median increased by **5.5%**. Each pair used the same prompt, greedy sampling and output length. The baseline and fast output hashes matched for all three prompts in both rounds. Speed varied with workload and run order. Six short runs per configuration establish a short-completion result; sustained generation speed remains unmeasured. The highest sampled CPU temperature was **88.8°C** during the back-to-back comparisons, close to the 90°C stop.

The earlier CPU profile showed that expert and dense matrix multiplication used most of a decode step. A candidate that redistributed expert rows and changed the Q4_K dot-product accumulation returned 26.17 tok/s versus 26.37 for its control. The launcher divides long, single-row activation operations among the CPU workers. Each worker evaluates the original scalar operation on its own elements. At the original cap, the initial prose screen went from 26.37 to 27.44 tok/s. In the final prose pair, the original and optimized backends at the same cap delivered 24.93 and 26.36 tok/s. The faster optional mode also raises the workload's utilization cap from 560 to 640 on the scheduler's 0–1024 scale.

[Per-run timings, temperatures and output hashes](benchmarks/speed-results.csv) · [Raw benchmark logs](benchmarks/runs) · [CPU patch](patches/wide-unary.patch)

## Running Inkling

From this folder, the ordinary command uses the optimized CPU backend with the original cap. Select fast mode on external power with Balanced selected, or select the original backend and cap for comparison.

```bash
./run-inkling "On the library shelf,"
./run-inkling --fast "On the library shelf,"
./run-inkling --baseline "On the library shelf,"
```

All modes monitor the CPU sensors, save temperature and clock samples under `benchmarks/temperatures/`, and stop the workload if a reading reaches 90°C. Both fast modes request a 50 ms polling interval. At 78°C they lower the CPU cap from 640 to 560 for the rest of the session. They also stop if external power disconnects. [Long-prompt validation](benchmarks/thermal/README.md) The polling guard can only act on temperatures Linux reports while the system is responsive. The earlier abrupt reboot still has an unknown cause.

## Reusing a prompt

For repeated requests, keep the model in memory by starting the foreground server. Press Ctrl-C to release it. The server listens on the laptop's loopback interface. This model takes raw text through the completion endpoint.

```bash
./run-inkling --fast --serve
```

Send a raw prompt from a second terminal.

```bash
curl --silent --show-error http://127.0.0.1:8092/completion \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"On the library shelf,","n_predict":64,"cache_prompt":true}'
```

In a streaming test, the first text for a fresh 384-token prompt arrived in **4.53 s** after the request. Repeating it reused 380 prompt tokens and returned the first text in **0.11 s**. Both requests generated 16 tokens at about 26.3 tok/s with identical text. The server had already loaded the model for both measurements. A fresh prompt with a different prefix must still be processed. [Streaming request timings](benchmarks/runs/20261212T025252Z-warm-server/measurements.json)

## Reproducing a CPU comparison

The project-local backend is built against a tuned llama.cpp checkout: tag `b12973`, commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523`, with three pinned upstream pull requests applied. Its build provides the other objects and libraries. The `llama-completion` binary comes from the same release's Linux ARM64 Snapdragon archive. [Patches, hashes and sources](patches/llama.cpp/README.md)

To recreate that runtime under `~/local-ai/qwen4-cpu`, the layout the launcher expects, run `./setup-runtime.sh`. It needs `git`, `curl`, `cmake`, `ninja`, a C/C++ compiler and Python. It downloads and hash-checks the release archive, clones the tag, applies and hash-checks the patches in a worktree, and builds the shared libraries and `llama-server`. Then it runs `benchmarks/build-backend.py`. If an existing tree is already in place, the script reuses it. Set `BUILD_JOBS=3` to reduce heat and memory use while compiling. The GGUF weights are obtained separately.

Run the following commands from this directory.

```bash
python benchmarks/build-backend.py
python benchmarks/test_guard.py
python benchmarks/compare.py control --tokens 160 --prompt prose
python benchmarks/compare.py fast --tokens 160 --prompt prose --lib runtime --cap 640
```

The comparison tool writes a fresh directory in `benchmarks/runs/` per invocation. Run one workload at a time. The second validation round started each run after the hottest monitored sensor fell to 64°C or below.

## Adreno X2-90 output projection

The experimental Vulkan kernel scores Inkling's 201,024 vocabulary entries from a 2,304-element activation. A standalone test used the actual Q6_K output weights and a deterministic activation exactly representable in Q8_K. Across seven measured iterations after warm-up, the full head took a median of 5.84 ms on Adreno, including submission and readback, and 4.90 ms on twelve CPU workers. The relative RMS difference across the logits was 1.07 × 10⁻⁷.

For the completion test, one worker submitted 67,008 rows to Adreno, and eleven workers computed the other 134,016 rows on the CPU. Both configurations ran the project-local CPU backend on Balanced at cap 640, with identical greedy sampling, 96 requested tokens, and a 90°C cutoff across CPU and GPU sensors. Each pair produced byte-identical output.

| Prompt | CPU generation | CPU + Adreno generation |
| --- | ---: | ---: |
| Prose | 28.93 tok/s | 23.39 tok/s |
| Code | 28.51 tok/s | 24.24 tok/s |

The peak observed temperature in these four runs was 73.3°C. The normal launcher uses the faster CPU configuration. To reproduce the GPU tests on this laptop, run the following from the project directory on AC and Balanced.

```bash
benchmarks/adreno/test-head
benchmarks/adreno/test-head --completion --tokens 96 --cap 640 --prompt prose
INKLING_GUARD_GPU=1 python benchmarks/compare.py adreno-control --lib runtime --tokens 96 --cap 640 --prompt prose
```

The build uses the existing local llama.cpp headers, Vulkan headers, and Adreno host helper identified in the [test script](benchmarks/adreno/test-head). The two completion modes share the same CPU backend. The experimental hook handles only the single-token output projection.

## SME and speculative generation screen

Use the optimized CPU launcher for this model. No tested replacement passed both placement and speed checks.

* The [isolated SME module](https://github.com/JLuethe/snapdragon-x2-opencl-lab/blob/main/sme-module.py) and its control returned identical eight-token sequences on a synthetic 64-ID input. The panel.sh placement gate failed. The 48 Q4_0 tensors in Inkling-experts-Q4_0 are routed expert weights. This module handles dense matrices only. The test used an isolated b12973 build and never changed the launcher.
* A 16-token CPU screen with four small cores, utilization clamp 380 and three repeats reached 47.26 tok/s on Llama 1B and 33.85 on Qwen2.5 1.5B. Their vocabularies differ from Inkling's 200,058 entries. Neither can directly propose matching IDs. See benchmarks/draft.csv.
* A tokenizer-only replay used archived outputs with at least 64 tokens, including repeated benchmark texts. A 2-token suffix proposing up to four tokens reduced simulated verifier calls from 11,879 to 9,873. A 5-token suffix accepted 1,354/1,712 proposals but saved fewer passes. This ignores verification cost and provides no wall-time speedup estimate. See benchmarks/lookup.csv.
* The Cascade copy cache slowed down its target model. Inkling needs fresh routing and a direct read baseline before considering another copy. Existing engine crossover tests favor CPU for every tested prompt length.

Run bash benchmarks/lookup.sh, draft.sh and panel.sh from the project root using the benchmarks/ path. Export H for the HexEngine lab, O for the OpenCL lab and V1 for the b12973 Cascade source/build. The panel gate requires the sibling lab's generated greedy binary and 64-ID file. A missing placement marker returns nonzero by design.

## Direct eight-expert decode path

The isolated route module partitions output rows from the eight selected experts directly across CPU workers on single-token calls. It keeps the model's weight layout, activation conversion, dot primitives and post-scale. Multi-token batches retain upstream routing. It skips building and scanning a 128-entry table during supported one-token calls. No expert copies or route prediction are required.

Four capped cores, one untimed-for-comparison warm-up per text, then direct, baseline, baseline, direct. Each run forces 32 greedy steps and compares all 200,058 logits at all 33 positions against the warm-up. There were zero numerical differences. Timings cover decode and greedy argmax. Prompt and logit comparison time are excluded.

| Model | Cores | Text | Baseline tok/s | Direct tok/s | Change |
|---|---|---|---:|---:|---:|
| Experts Q4_0 | 0–3 | prose | 7.87 | 7.47 | −5.1% |
| Experts Q4_0 | 0–3 | Python | 7.50 | 7.69 | +2.6% |
| Q4_K_M | 6–9 | prose | 11.20 | 11.75 | +4.9% |
| Q4_K_M | 6–9 | Python | 11.24 | 12.15 | +8.1% |

[Q4_0 samples](benchmarks/route-q40.csv) and [Q4_K_M samples](benchmarks/route-q4km.csv). Peaks 53.2 and 58.3°C respectively. Compare only within rows. Core selection differs and two repetitions per setting leave considerable uncertainty. Keep the launcher unchanged until repeated tests at production thread counts.

Build with bash "$O/probe-guard.sh" taskset -c 0 python3 benchmarks/build-backend.py --route. Use bash benchmarks/route-test.sh ink1 Inkling-experts-Q4_0.gguf or INK_CORES=6-9 bash benchmarks/route-test.sh ink2 Inkling-2-Mini-Base-Q4_K_M.gguf from the repository root. Use fresh labels. H, V1 and O refer to the same lab directories as the SME control. The experiment uses the tuned wide-unary backend with a single scheduler and enables INKLING_ROUTE only between generations.

A follow-up with 12 threads on cores 6–17 hit the early guard at 70.2°C. That run was terminated and its incomplete timings are excluded. There is no validated production thread-count improvement.

## Routed prompt operator on four cores

[108 paired graph timings](benchmarks/slot-sme.csv) used the first-layer routes from three recorded histories, randomized Q4_K weights and changing FP32 inputs. Each step rotates the token order. The baseline is b12973 CPU_REPACK MUL_MAT_ID. The experimental ggml custom node groups by expert, assigns larger groups first using padded tile cost, gathers input, executes SME and scatters to the original order. Both graphs use the same four-worker backend on cores 6–9. No changes to the launcher.

| History | Tokens | Wins out of 36 | Median stock time / candidate time | Stock first | Candidate first |
|---|---:|---:|---:|---:|---:|
| 1 | 89 | 35 | 1.115 | 1.043 | 1.169 |
| 4 | 104 | 36 | 1.162 | 1.132 | 1.260 |
| 7 | 108 | 36 | 1.147 | 1.078 | 1.189 |

All 44,384,256 timed outputs matched exactly. Peak sampled temperature during these graphs was 43.4 °C. Order matters, and the repetitions share routing patterns. This measures one operator with synthetic K=256, M=512 and 128 experts. These are batched prompt tests, with no evidence yet of a generation gain.

The first dense arithmetic implementation differed by up to 0.00001526. Matching the ordered GEMV accumulation eliminated the differences. Spawning workers per call still lost six of twelve pairs. The custom node reuses the CPU worker pool. A production patch needs a fallback for unsupported geometry, a measured threshold per occupancy, workspace accounting and tests on complete prompts. Never substitute this path for general MUL_MAT_ID or mix dense and routed accumulation contracts.

To reproduce, set H to the HexEngine lab, O to [OpenCL lab 190853c](https://github.com/JLuethe/snapdragon-x2-opencl-lab/commit/190853c), V1 to the pinned runtime build root and N to the private trace root with inkling-{1,4,7}/out. Run `bash benchmarks/slot-sme.sh FRESH_ABSOLUTE_DIRECTORY` and summarize with benchmarks/slot-sme-report.py under the same guard. The harness requires assertions and a 64-byte SME streaming vector.

### Cache pressure

[Dependent reads](benchmarks/slot-residency.csv) walk all 1,152 shuffled cache lines of a synthetic 72 KiB expert after walking zero to 127 others. Randomized gap order, 31 trials per gap. CPU 6 took 3.802 µs with no interference and 8.854 µs after 127 other experts. CPU 0 rose from 6.146 to 9.115 µs. Median L2 refill counts were zero at every gap. Treat the timings as latency under competition. Cache residency and the level serving these reads remain undetermined. Reproduce with benchmarks/slot-residency.sh and summarize the fresh directory using benchmarks/slot-residency.py.

### Longer gaps and grouped counters

The [extended probe](benchmarks/slot-pressure.csv) brackets each dependent 72 KiB walk with a synchronized userspace PMU group. The first pass follows a randomized gap of 0 to 1,024 other 72 KiB groups. The second repeats immediately. These are synthetic memory references with no weight calculations. Run benchmarks/slot-pressure.sh in a fresh directory and process with benchmarks/slot-pressure.py under the guard.

On CPU 6, median first-pass time rose from 4.375 µs at zero gap to 7.187 µs after 32 groups (2.25 MiB) and 9.114 µs after 1,024 (72 MiB). At that last gap, the immediate repeat took 4.271 µs. Median L2 read misses dropped from five to zero. CPU 0 had 17 then zero L2 read misses after 72 MiB. Its first walk took 10.051 µs and the second 7.500 µs. Each gap used 21 trials. The probe includes counter and clock overhead and relies on hardware-specific event definitions. It measures a physical reuse penalty by competing footprint. It cannot infer the exact residence time of any specific expert or convert bus events to DRAM bytes.
