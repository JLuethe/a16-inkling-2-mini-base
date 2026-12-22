# ggml CPU single-token expert routing proposal

Status — experimental draft for b12973. Keep local until a warm speed advantage is reproducible, operator tests are ported and current upstream contribution conditions are met.

## Motivation

For a single token with distinct routed experts, the CPU can divide requested projection rows among workers directly. The [patch](general.patch) reuses existing activation conversion and dot products, preserves output slot indexes and applies the existing scale operation. It skips construction and traversal of the generic grouped expert schedule in this limited case.

## Boundaries

Limit the prototype to quantized Q4_0, Q4_K, Q5_0 or Q6_K weights with FP32 source activations, one token, 1–16 requested IDs, broadcast or per-slot activations and contiguous output. Use stock execution for reference mode, multi-token graphs and repeated active IDs. Inactive IDs write zero. Read IDs using their byte stride. The GGML_CPU_DIRECT_ID environment switch is for A/B tests only.

The previous draft changed 152 of 280 outputs on the first repeated-ID case with Q4_0, 32 experts, all eight slots selecting expert 1, broadcast input and one worker. Grouping repeated IDs can dispatch a different arithmetic path in stock. The exact source of the numerical discrepancy was not isolated. The revised guard keeps those cases on stock.

## Reproduction

From the Inkling repository root, with H and V1 as described in [routing validation](ROUTING.md), run `bash benchmarks/route-coverage.sh FRESH_ABSOLUTE_DIRECTORY`. This verifies patch applicability, checks generated code against the stored diff, builds an isolated instrumented module and compares the generic and candidate paths. The test fills destinations with invalid bytes before each call and requires finite numeric equality.

- The [original set](general.csv) passed 896 comparisons, 172,480 outputs and 896 dispatch markers.
- The [additional set](general-extra.csv) passed 192 comparisons and 71,680 outputs on strided IDs. The 64 distinct single-token comparisons used direct routing. The other 128 exercised repeated IDs and two-token fallback.
- All 244,160 output comparisons passed on the pinned ARM build. The extension peaked at 44.0°C.

The model-level tests in this repository use different routing variants. Their timing is insufficient to claim a gain from this revised patch. Repeat on current upstream with matched warm ABBA pairs and additional architectures before proposing default dispatch. AI assistance was used in implementation, test generation and analysis.

## December 22 follow-up

The patch applies cleanly to both the pinned source and the December 22 upstream ggml-cpu.c at 3f463db4e79139350ce5ab235de63bcc4bb5efdd. Only the pinned build was executed. Upstream now allows BF16 output. The private implementation stores float, so the patch and both local route headers now explicitly require FP32 output. [Predicate check](direct-types.py) compiles the actual dispatch condition and checks F32 acceptance plus BF16 and F16 rejection. Run it under the guard with V1 set. Full upstream BF16 graph coverage remains necessary.

Reproduce with `bash benchmarks/direct-warm.sh NEW_ABSOLUTE_DIRECTORY` and the same N trace root as the SME operator. This repeats the earlier coverage suite, verifies 5,616 dispatch markers including warmup and rebuilds with trace calls removed. Each timing pair replays 108 distinct time steps with changing input and expert IDs. Both runs of each pinned configuration use the same history, inputs and randomized weights. Timings exclude input writes, output poison and comparison. All scores were finite and equal. Each row reports the median stock time divided by direct time across twelve pairs.

| Format | Input rows | Four workers | Repeat | One worker | Repeat |
|---|---:|---:|---:|---:|---:|
| Q4_0 | 1 | 1.0834 | 1.0830 | 1.0513 | 1.0550 |
| Q4_0 | 8 | 1.0844 | 1.0890 | 1.0549 | 1.0548 |
| Q4_K | 1 | 1.0738 | 1.0743 | 1.0485 | 1.0505 |
| Q4_K | 8 | 1.0725 | 1.0707 | 1.0483 | 1.0490 |

The persistent pools won 95/96 [four-worker](direct-four.csv) [pairs](direct-repeat-four.csv) and 94/96 [one-worker](direct-one.csv) [pairs](direct-repeat-one.csv). The [default pool](direct-warm.csv) had unstable timing including Q4_0 broadcast regression. Pool lifetime and affinity changed together. These results cannot explain the original model-level regression by themselves. Use direct-warm.py CSV under the guard to recompute the ratios. No performance forecast for other architectures or full generation.

Related work to compare before proposing a change includes [small-batch balancing](https://github.com/ggml-org/llama.cpp/pull/34600), [inactive rows](https://github.com/ggml-org/llama.cpp/pull/35105) and [repacked projections](https://github.com/ggml-org/llama.cpp/pull/32946). This candidate is for the regular CPU path only.

## Current upstream review

Run `python3 benchmarks/export-direct.py PATH_TO_GGML_CPU_C` under the lab guard to emit the current diff. The script requires an unmodified source file, applies general.patch with zero fuzz in memory and verifies the float guards and insertion site. The resulting review variant replaces the environment lookup with a compile-time switch so all workers agree on eligibility.

On [llama.cpp 3f463db](https://github.com/ggml-org/llama.cpp/commit/3f463db4e79139350ce5ab235de63bcc4bb5efdd), the original hunk shifted by 41 lines. The regenerated diff applied with zero fuzz. AArch64 syntax checks passed with GGML_CPU_EXPERIMENTAL_DIRECT_ID both defined and undefined using matching upstream headers. The previous build's headers lacked PTQ1_0. Current-tree linking, the operator suite and model generation remain pending. This change covers the direct single-token path. Persistent history and predictive scheduling remain separate experiments.
