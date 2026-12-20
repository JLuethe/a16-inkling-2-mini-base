# Decode bandwidth, synchronization, and expert quantization

December 11, 2026 on the Zenbook A16. The original GGUF and the tuned CPU backend served as controls. The candidate changes 12 expert down-projection tensors from Q8_0 to Q5_0. On six matched 160-token completions per model it raised median generation from **28.65 to 29.39 tokens/s (+2.6%)**. Earlier CPU measurements in the project history used a different session. Use the controls from this session to estimate the change.

```bash
./run-inkling --fast-down5 "On the library shelf,"
```

This opt-in selects the smaller local model on AC and Balanced. Ordinary and `--fast` runs use the original GGUF. The same model selection works with `--serve`.

## What the GGUF contains

The header reports 24 physical layers, 128 routed experts, eight active experts, and three passes through layers 6–17. That gives 48 layer visits per generated token. Twelve down-projection tensors were already Q5_0. The twelve Q8_0 tensors account for **20 of the 48 visits**. Their row width is 1,152, so the runtime's 256-weight Q5_K and Q4_K blocks cannot encode these rows directly. Q5_0 uses 32-weight blocks and is already supported here. The candidate is 15,949,263,488 bytes, down from 17,478,087,296. Its other 692 tensor payloads were compared byte for byte. [Original tensor inventory](tensors.csv) · [Verification](verification.txt)

| Logical weight bytes per output token | Original | Q5_0 candidate |
|---|---:|---:|
| Active expert gate and up projections | 1.147 GB | 1.147 GB |
| Active expert down projections | 0.860 GB | 0.701 GB |
| Attention weights | 0.747 GB | 0.747 GB |
| Vocabulary output projection | 0.380 GB | 0.380 GB |
| Loop controllers | 0.227 GB | 0.227 GB |
| Other weights, including router and norms | 0.059 GB | 0.059 GB |
| **Total estimate** | **3.420 GB** | **3.261 GB** |

The estimate counts selected expert rows at 8/128 per visit, the output head once, and loop controllers on the second and third core passes. It omits activation and KV traffic and assumes the listed weights are read on each applicable visit. Cache reuse and rereads affect physical memory traffic. Converting the eligible tensors saves about **159 MB of logical reads per token**, or 4.7%.

## Bandwidth and CPU profile

Twelve workers pinned individually to cores 6–17 read 1.5 GiB of resident memory in disjoint, sequential ranges at cap 640. After a warm-up, the median of eleven timed passes was **145.56 GB/s**. Original decode at 28.645 tokens/s implies about **98 GB/s of logical weight reads**, 67% of that streaming result. The ratio is a comparison to sequential access. It cannot distinguish cache hits, scattered expert reads, or actual DRAM saturation. [Benchmark source](read-bandwidth.cpp) · [Timed passes in GB/s](read-gbs.csv)

A three-second `perf record` window during original-model prose generation collected 17,675 user-mode cycle samples, with zero lost. **19.01%** of sampled worker cycles were in `ggml_barrier`, **35.99%** in the Q4_K × Q8_K dot kernel, and **9.09%** in the Q8_0 × Q8_0 dot kernel. The barrier figure includes waiting for the slowest worker. It does not measure the wall time recoverable by removing barriers. The existing build already enables KleidiAI and targets ARM i8mm, BF16 and dot-product instructions. The model graph already sends combined expert gate/up weights through one routed matrix multiplication. These findings make work distribution and fusion worth profiling alongside quantized dot kernels. [Symbol profile](perf-report.txt) · [Sampling log](perf-run.log)

## Completion speed and output quality

Both rounds used the same three prompts, 12 workers on cores 6–17, AC, Balanced, cap 640, 2,048 context, greedy sampling, and 160 requested tokens. Run order was reversed in the second round. The hottest monitored CPU sensor was at or below 62°C before each run. These results cover short completions.

| Prompt | Original, rounds 1 / 2 (tok/s) | Q5_0, rounds 1 / 2 (tok/s) | Generated output |
|---|---:|---:|---|
| Prose | 29.08 / 28.79 | 29.55 / 29.35 | Different across models |
| Code | 28.37 / 28.51 | 29.43 / 28.52 | Identical across models |
| Science | 28.27 / 28.78 | 29.60 / 29.22 | Identical across models |

The matched output hashes and prompt-processing rates are recorded with each timing. [Completion results](completion-results.csv)

For a quality screen, both models scored the same two excerpts of WikiText-2 test text, using eight 128-token chunks per excerpt and 63 scored tokens per chunk. Lower perplexity is better. Across the 1,008 scored positions the difference was negligible in this sample. Broader quality and long-context behavior remain unmeasured.

| WikiText-2 excerpt | Original perplexity | Q5_0 perplexity |
|---|---:|---:|
| Beginning | 10.0170 | 10.0152 |
| Middle | 14.0703 | 14.0710 |
| Combined, equal token counts | 11.8719 | 11.8711 |

[Original beginning](ppl-original-0.log) · [Candidate beginning](ppl-down5-0.log) · [Original middle](ppl-original-1.log) · [Candidate middle](ppl-down5-1.log)

## Huge pages

The kernel policy was `madvise`. On one 128-token code completion per condition, default mmap generated **28.70 tok/s**, anonymous loading **28.91**, and anonymous loading with `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` **28.24**. Peak anonymous huge pages reported by the model process's `smaps_rollup` were 0.45, 16.54, and 16.71 GiB respectively. The anonymous-loading trial already obtained substantial huge-page coverage. Total invocation times were 5.89, 7.37, and 6.47 seconds. The launcher keeps its existing loading mode. The installed CLI spells anonymous loading `--load-mode none`; its rejected `--no-mmap` invocation is retained in the run history. [Page residency in KiB, mode / anonymous huge pages / RSS](page-residency.csv) · [Timings](completion-results.csv)

## Speculative decoding

A Btrfs copy-on-write clone kept the original tensors and changed two draft-only metadata fields: loop count from three to one and the variable-loop flag to true. The local loader uses that flag to allow one pass. The target loaded the original three-loop GGUF. The first two attempts stalled during server initialization. A sample during the stall landed almost entirely in the CPU barrier. Giving the one-loop context an explicit pinned worker pool allowed the test to finish. The runner removes the temporary draft after the server exits. [Experiment runner](speculate.py) · [Draft worker pool](draft-pool.cpp)

| Original three-loop target, 96 tokens per request | Prose tok/s | Code tok/s | Greedy text versus control |
|---|---:|---:|---|
| Target alone | 28.41 | 28.03 | Reference |
| N-gram lookup | 28.55 | 27.91 | Both matched |
| One-loop draft, up to three proposed tokens | 10.47 | 18.99 | Code matched, prose differed |

The target accepted **37/99 (37%)** draft tokens on prose and **68/72 (94%)** on code. Even the high-acceptance code case ran slower with drafting and verification. The differing prose hash means exact greedy equivalence was not demonstrated by this implementation. The n-gram runs reported no draft counts on these prompts. [Target timings and hashes](spec-none.json) · [N-gram results](spec-ngram-simple.json) · [One-loop results](spec-draft-simple.json)

## Reproduction

Run from the project root on external power with Balanced selected. The existing guard records CPU sensors and terminates its workload at 90°C. In this series, the quality screen came closest at **89.6°C**. The guard polls Linux sensors while the machine is responsive.

To rebuild a separate candidate in a fresh directory, use the pinned local backend and an exact tensor-type map. A plain `--tensor-type` command with an overall model quantization preset can change additional weights.

```bash
project=$PWD
work=$(mktemp -d "$project/quant-test.XXXXXX")
src="$project/Inkling-2-Mini-Base-Q4_K_M.gguf"
candidate="$work/Inkling-down-Q5_0.gguf"
export LD_LIBRARY_PATH="$project/runtime:$HOME/local-ai/qwen4-cpu/llama-tuned/build/bin"
bin="$HOME/local-ai/qwen4-cpu/accel-research/linux-arm64-snapdragon/llama-b12973/bin"
python benchmarks/ceiling/header.py "$src" --type-file > "$work/types.txt"
python benchmarks/guard.py --require-ac "$work/quant-temperature.csv" \
    uclampset -m 0 -M 560 taskset -c 6-17 "$bin/llama-quantize" \
    --allow-requantize --tensor-type-file "$work/types.txt" --output-tensor-type q6_k \
    --token-embedding-type q4_k "$src" "$candidate" Q4_K_M 4
python benchmarks/guard.py --require-ac "$work/verify-temperature.csv" \
    uclampset -m 0 -M 560 taskset -c 6-17 python benchmarks/ceiling/header.py "$src" --verify-down5 "$candidate"
python benchmarks/compare.py down5-check --model "$candidate" --lib runtime --cap 640 --tokens 160 --prompt prose
```

For bandwidth, compile `read-bandwidth.cpp` with `c++ -O3 -fopenmp` and run it through the guard at cap 640 on cores 6–17. Each output row is a zero-based pass number and decimal GB/s. For profiling, the original 192-token prose command ran under `perf record -D 2500-5500 -F 499 -e cycles:u` inside the same guard and affinity settings. Prompt processing had finished before sampling began. The timed perf window ends the profiling workload early, so throughput figures come from the separate full-length completions.

For perplexity, use the `wiki.test.raw` file fetched by the pinned llama.cpp checkout's `scripts/get-wikitext-2.sh`. Its SHA-256 was `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`. Split its bytes with `splitlines(keepends=True)` and take 120 lines starting at index 0 and at index `len(lines)//2`. For each model and excerpt run `llama-perplexity` under the guard at cap 560 with `-c 128 -b 128 -ub 64 --chunks 8 --offline --device none -ngl 0 --no-repack -t 12 -tb 12 --cpu-range 6-17 --cpu-strict 1 --cpu-range-batch 6-17 --cpu-strict-batch 1`.

For the speculative server tests, set `mode` to `none`, `ngram-simple`, or `draft-simple` and select a fresh directory for the results. The runner sends identical greedy requests to a loopback server and records complete response timings and content hashes.

```bash
mode=draft-simple
work=$(mktemp -d)
python benchmarks/guard.py --require-ac "$work/temperature.csv" \
    uclampset -m 0 -M 640 taskset -c 6-17 python benchmarks/ceiling/speculate.py "$mode" "$work"
```

## Remaining proposals

The clearest exact-output experiment from the profile is to measure worker imbalance around routed matrix multiplies, then test a targeted scheduling or fusion change against greedy output hashes. Output-head Q4_K, approximate shortlists, compiler PGO/LTO, Q4_0 conversion from source weights, prompt-only GPU offload, and an alternative-runtime port were outside this measurement series. Their speed and quality on this laptop remain open.

## Projection limits from the two barrier traces

[The offline replay](traffic.json) combines the tensor inventory with the recorded 48 expert layer visits per generated token and eight active experts. Logical reads for the expert matrices total 2,006,581,248 bytes per token before cache reuse. The projections occupied 14.65 ms per prose graph and 14.84 ms per code graph. The vocabulary projection occupied only 2.77 and 2.81 ms. Eliminating that projection entirely would improve recorded graph time by a factor of about 1.084 on either trace, assuming all other work stays constant.

A 256-candidate selector has a theoretical time budget of 2.77–2.80 ms if rescoring scales linearly with candidate count. Random gathers, conversion and synchronization consume some of this budget. A change to the output head alone is unlikely to deliver a large end-to-end gain.

Run `python3 benchmarks/ceiling/traffic.py` from the repository root. For a trace containing actual router IDs, add `--routes routes.json`. Each array element represents a token with 48 ordered visits, each containing eight distinct integer IDs. The replay compares consecutive tokens with a shuffled control and simulates an initially empty LRU cache keyed by physical layer and expert. It counts both expert weight matrices per hit. The historical barrier CSVs lack router IDs, so no measured cache hit rate is claimed. Repeated and disjoint synthetic inputs verified the overlap endpoints.

## Shortlist and cache replay, December 20

The [four fixed inputs](inputs.json) produced 193 positions including special tokens on the original model. Each row in [the results](selection.json) covers one teacher-forced sequence. The route trace has eight distinct IDs at each of 48 layer visits. The simulator plays those visits in token order, starting empty. Overlap is mean same-visit intersection divided by eight. The control shuffles token order once with seed 42.

| Input | Adjacent overlap | Shuffled | Previous top 256 misses | Top 1024 | Top 4096 | Adaptive |
|---|---:|---:|---:|---:|---:|---:|
| Punctuation | 64.3% | 52.4% | 0/38 | 0 | 0 | 0 |
| Numbers | 48.5% | 53.7% | 36/52 | 15 | 5 | 28 |
| Code | 41.8% | 27.4% | 9/57 | 3 | 0 | 5 |
| Prose | 44.2% | 34.2% | 13/42 | 5 | 1 | 5 |

Whole-expert LRU at 8, 32 and 128 MiB had zero hits. At 512 MiB, hits represented 613–673 MB per token out of 2,007 MB logical expert reads. This idealized saving assumes free cache hits. A RAM cache on a shared-memory laptop would still consume bandwidth.

A miss means the current full-vocabulary argmax was absent from the previous position's shortlist. Adaptive uses 256 when the previous top two logits differ by at least 2, otherwise 4096. It missed 38 of 189, versus six with fixed 4096. Keep full projection for exact generation. These small fixtures do not estimate production miss rates.

Compile capture.cpp with C++17 against b12973 include and ggml/include, linking llama, ggml-base and ggml. For each key in inputs.json, write the string without an extra newline and run under the thermal guard with two CPU cores. For example, use the following command as the guard payload and redirect stdout to prose.log.

```sh
./capture Inkling-2-Mini-Base-Q4_K_M.gguf prose.txt prose.bin
```

Run selection.py with the directory containing the four .log and .bin pairs. Raw logits stay local. The vocabulary exposes 200058 entries while the padded projection has 201024 rows.
