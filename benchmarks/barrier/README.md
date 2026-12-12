# Where decode time goes between barriers

December 11, 2026, Zenbook A16, AC, Balanced, cap 640, 12 workers on cores 6–17, original Q4_K_M GGUF, greedy 160-token completions.

`build-trace.py` builds `runtime-trace/libggml-cpu.so.1`: the project backend (wide-unary patch) plus timing hooks in the graph loop of the pinned checkout's `ggml-cpu.c`, including its local changes. With `INKLING_BARRIER_TRACE=<csv>` set, every worker timestamps the start and end of each graph node. Thread 0 aggregates after each barrier, keyed by node name or by weight type and shape for unnamed matrix multiplies. Only single-token decode graphs are counted. Without the variable, the hooks do nothing. `summarize.py` prints per-token totals and the costliest nodes. `run-series.sh` alternates untraced and traced runs with a 64 °C cool-down.

The traced prose output was byte-identical to the untraced control (`a3ad48e1…`). Traced runs reached 27.2–27.8 tok/s; one earlier, hotter traced run reached 23.8.

## Result

| Per decoded token | Prose | Code |
|---|---:|---:|
| Graph compute (thread 0, first node to final barrier) | 35.73 ms | 36.16 ms |
| Quantized matrix multiplies (experts, attention, router, output head) | 23.68 ms | 23.98 ms |
| All other nodes (5,593 per token) | 10.11 ms | 10.21 ms |
| Barrier release latency (sum over nodes) | 1.94 ms | 1.97 ms |
| Between graphs (sampling, graph build, inputs) | 0.48 ms | — |

A decode step runs **6,090 nodes**, each followed by a barrier. The quantized multiplies already stream near the 145.6 GB/s sequential-read result for these cores:

| Node | ms/token | Logical bytes | Rate |
|---|---:|---:|---:|
| Expert gate/up (48 visits) | 8.44 | 1.147 GB | 136 GB/s |
| Expert down (48 visits) | 6.21 | 0.860 GB | 138 GB/s |
| Attention Q and gate, Q4_K 2304×3072 (96) | 2.86 | 0.382 GB | 134 GB/s |
| Output head, Q6_K 2304×201024 (1) | 2.77 | 0.380 GB | 137 GB/s |

Worker imbalance inside these multiplies is small. The last-arriving worker varies across all twelve cores, and summed lateness per thread is 1.2–2.4 ms per token. There is no consistently slow core to rebalance.

The remaining ~12 ms per token (about one-third) sits in thousands of small nodes and their barriers: element-wise ops, norms, concat/copy, the F32 loop-controller projections (`f32 4608×64` ×96 and `f32 64×2304` ×192 per token, ~1.9 ms combined), and dozens of tiny F32 multiplies. Most of these run on one or two workers while the rest wait.

## Implication

At the measured streaming rate, the 3.42 GB of weights per token would take about 23.5 ms, roughly 42 tok/s. The exact-output lever is fixed per-node cost rather than matmul work distribution. Candidates:

1. **Serial runs of small nodes.** Let thread 0 execute a run of consecutive small non-matmul nodes with one barrier at the end, instead of a barrier per node. Row-split element-wise ops give the same results on one thread, so output should match. Confirm with output hashes.
2. **Fuse Inkling-specific chains** (attention-residual, loop-gate, norm and scale sequences) into fewer graph nodes.
3. **Better split for the F32 loop-controller projections**, which show the largest spread relative to their size.

## Reproduce

```bash
python benchmarks/barrier/build-trace.py
benchmarks/barrier/run-series.sh prose code
python benchmarks/barrier/summarize.py benchmarks/barrier/results/trace-prose.csv 30
```
