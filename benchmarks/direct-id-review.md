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
