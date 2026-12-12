# Reducing synchronization during single-token decode

This tests the hypothesis from the [worker timing trace](../barrier/README.md) on the original Inkling Q4_K_M GGUF. All throughput comparisons used the project CPU backend with its wide-unary patch, 12 workers on cores 6–17, AC, Balanced, cap 640, greedy sampling, and the 90°C workload cutoff. Each throughput run started after the hottest CPU sensor fell to 62°C or lower for the serial stretch test and 58°C or lower for the later tests. Runs were sequential.

## Serial stretches

At a limit of 4,096 F32 output elements, worker 0 ran 2,324 eligible arithmetic, copy, fill, and concat nodes in 1,058 stretches on the reported decode graph. The other workers waited at the next parallel operation. This removed **1,266 synchronization points**, about one in five. The existing RMS-norm/multiply fusion, operations with internal barriers, prompt evaluation, and graphs with an abort callback used their ordinary execution path.

| 160 requested tokens | Tuned CPU control | Serial stretches |
|---|---:|---:|
| Prose | 28.68 tok/s | 28.53 tok/s |
| Code | 28.82 tok/s | 28.29 tok/s |
| Science | 27.97 tok/s | 27.83 tok/s |

Each pair produced byte-identical generated text. A separate 128-token prose sweep on the same experimental binary obtained 28.43 and 28.37 tok/s with grouping disabled, 28.47 at a 512-element limit, 28.22 at 2,304, and 27.15 at 8,192. Reducing the number of barriers alone did not improve these completions. At the trace-wide average release time (1.94 ms over 6,090 nodes), the 1,266 removed barriers represent roughly 0.40 ms per token. Each stretch has its own release cost, so this is an estimate. Grouping also changes which worker computes each result and where the next operation reads it. The timings do not isolate the cost of either effect.

A narrower test grouped 1,707 single-row arithmetic or norm operations into 735 stretches and preserved GGML's existing fused RMS-norm/multiply result within a stretch. At 4,096 elements it measured **28.43 vs 28.46 tok/s** on prose, **28.81 vs 28.57** on code, and **28.98 vs 28.96** on science (candidate vs same-binary control). One pair per prompt shows little separation.

## Parallel arithmetic and F32 controller projections

The CPU executor recognizes two graph patterns that occur repeatedly in this model. One combines a residual addition with its following scale. The other combines a loop-gate multiplication with the following subtraction or addition. Each worker computes a disjoint span of the final vector. The experiment preserves FP32 operation order, disables multiply-add contraction for this kernel, and checks shapes, uses and memory overlap before skipping an intermediate. Existing RMS-norm/weight fusion continues to run. These changes fuse execution of existing nodes; the saved model graph and weights stay the same.

The F32 controller experiment assigns contiguous ranges of output rows to the workers for the 4,608×64 and 64×2,304 single-vector projections. It calls the existing GGML dot kernel and bypasses dynamic chunk scheduling and its synchronization. Matrix multiplies with other weights or shapes follow the ordinary implementation.

The 128-token prose screen measured 28.80 and 28.94 tok/s for controls bracketing the experiments. Fusing 384 pairs gave 28.68, splitting 288 controller projections gave 28.84, and enabling both gave 29.23. Independent 160-token comparisons and the raw-score check are recorded below.

| 160-token completion | Control, rounds 1 / 2 (tok/s) | Fused pairs + controller splits, rounds 1 / 2 (tok/s) |
|---|---:|---:|
| Prose | 28.71 / 28.60 | 28.48 / 28.57 |
| Code | 27.83 / 28.43 | 28.69 / 28.70 |
| Science | 28.26 / 28.61 | 28.89 / 28.64 |

The six-run median increased from **28.515 to 28.665 tok/s (+0.53%)**. Code was faster in both rounds, prose was slower in both, and the science difference varied by round. This is a small, prompt-dependent result. The ordinary launcher continues to use the established tuned backend.

## Output checks

All 160-token candidate completions in the three-prompt comparisons had the same SHA-256 text hash as their corresponding controls. Separate 32-token audit runs compared 200,058 raw F32 scores for every qualifying single-token graph. All 32 vector hashes per prompt matched the control for broad grouping, one-row grouping, and combined fusion/row splitting on prose, code, and science. The highest sampled CPU temperature in the experiments was 86.8°C.

## Reproduce

From the project root, build the experimental library alongside the current runtime.

```bash
python benchmarks/build-backend.py --group-small
python benchmarks/compare.py stretch-control --lib runtime --cap 640 --tokens 160 --prompt prose
INKLING_GROUP_LIMIT=4096 INKLING_GROUP_REPORT=1 \
  python benchmarks/compare.py stretch-test --lib runtime/grouped --cap 640 --tokens 160 --prompt prose
INKLING_FUSE_PAIRS=1 INKLING_SPLIT_CTRL=1 INKLING_GROUP_REPORT=1 \
  python benchmarks/compare.py combined-test --lib runtime/grouped --cap 640 --tokens 160 --prompt prose
```

Each feature can be tested independently. Unset the flags for an ordinary run of the same experimental binary. The grouping limit accepts 1–8,192 output elements. For single-row scheduling, add `INKLING_GROUP_ONE_ROW=1` to the stretch test. Cool down between runs on the same Balanced/AC configuration. [CPU patch](../../patches/group-small.patch) · [Per-run rates, temperatures, and hashes](results.csv) · [Raw outputs and timings](../runs)

To audit numerical output, compile the score hook and add `--preload /tmp/inkling-logits.so` to a separate comparison run for each configuration.

```bash
c++ -O2 -std=c++17 -shared -fPIC -I"$HOME/local-ai/qwen4-cpu/llama-tuned/ggml/include" \
  benchmarks/small-nodes/logits.cpp -ldl -lcrypto -o /tmp/inkling-logits.so
```

The hook hashes all 200,058 F32 vocabulary scores from each qualifying CPU graph after completion. Its per-vector hashes appear in the timing log. The summary CSV hashes their concatenated binary digests in execution order. Use the separate uninstrumented runs for throughput.
