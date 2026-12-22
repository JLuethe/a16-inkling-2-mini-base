# Expert prediction on unseen conversations

Each entry predicts **one expert** at a layer. It counts as a hit if the layer selects that expert among its routed set at the future position. This is fixed-text replay. An independent decoder may visit different histories.

The [three-model analysis](reuse-night.csv) covers two unseen texts per model. Threshold 0 always predicts the most frequent expert for that layer on a separate SQL conversation. For thresholds 1, 3 and 5, choose the most frequent currently active expert over the last five positions including the current one, breaking ties by smaller ID. Abstain if its count is too low. No history crosses conversations. Skip the first four positions and omit positions without a target. The estimated waste assumes one 64-byte line per wrong prediction. Cache hits and actual transfers are unknown.

| Model | Layer positions at distance 1 | Training-frequency hits | Threshold 1 hits | Threshold 3 precision / coverage | Threshold 5 precision / coverage |
|---|---:|---:|---:|---:|---:|
| Cascade V2a | 4,117 | 646 | 2,209 | 62.5% / 77.2% | 74.8% / 35.7% |
| Inkling Q4_K_M | 9,696 | 3,076 | 6,088 | 66.1% / 90.5% | 77.9% / 47.9% |
| Qwen4 IQ4_XS | 7,320 | 797 | 4,541 | 65.9% / 87.6% | 73.5% / 48.5% |

For Inkling, threshold 3 retained 5,799 of 6,088 hits and reduced the wrong-line estimate from 230,912 to 190,528 bytes. At distances 2 and 4 its precision fell to 60.2% and 56.2%. The high-confidence policy costs substantial coverage. No throughput claim follows from these traces.

## Reproduction

Use the [Cascade conversations](https://github.com/JLuethe/nemotron-cascade-3-snapdragon/blob/399b1c6/research/v3/conversations.txt), split on the three-dash separator with a trailing newline per text. Conversation 1 trains the static baseline. Conversations 4 and 7 evaluate all methods. Use the CPU-only [capture probe](ceiling/capture.cpp) on b12973 with two threads on cores 0 and 1, no repacking. For Qwen4 explicitly select LLAMA_LOAD_MODE_MMAP and LLAMA_LAZY_MODE_ON. The three arguments are the model, prompt file and /dev/null for unused logits. Save stdout and successful exit codes as out and exit in separate MODEL-ID folders under the input directory, with model keys cascade, inkling and qwen. Run benchmarks/reuse-night.py on that directory. Never include failed or incomplete traces.

A previous Inkling conversation 0 capture was interrupted when systemd-oomd killed the terminal scope. It is excluded. New captures ran one at a time with memory guardrails, using the isolated runner for all new requests after the interruption. Peak recorded temperature for the analysis set was 56.3°C.

## Row prefetch with live CPU generation

Use [distance.sh](distance.sh) with the weighted routing module built from route-v2.h, H pointing to the HexEngine lab, V1 pointing to the b12973 checkout, and N an existing fresh scratch directory. Build the process counter wrapper from H/scripts/pmu.c as H/local/pmu. Workers use cores 0, 1, 6 and 7 with uclamp maximum 340. The direct route partitions the projections for eight experts. It can prefetch a later row of the current expert, independently of the speculative next-token experiments above. Expert IDs and the last-row boundary are checked before issuing hints.

The [16-step sweep](distance.csv) has one warmup and two reversed passes per mode. Generic, dynamic, equal, weighted with no hints and weighted at 1, 4 and 16 rows use codes −3, −2, −1, 0, 1, 4 and 16. Equal assignment averaged 7.659 tokens/s, dynamic 8.364 and weighted without hints 8.396. The 16-row setting led the three hint candidates at 8.384 tokens/s.

The [128-step comparison](distance-long.csv) uses an independent story. The initial attempt overlapped an unintended server load, so it was discarded. These figures come from a clean repeat with one warmup and two measured runs per mode. All logits matched. The short and long jobs peaked at 57.1°C and 47.5°C respectively.

| Mode | Median tokens/s | Range |
|---|---:|---:|
| Generic | 8.134 | 8.128–8.139 |
| Weighted | 8.196 | 8.191–8.200 |
| Weighted, 16 rows ahead | 8.187 | 8.186–8.189 |

The weighted gain of 0.76% over generic exceeds the within-pair spread on this story. Two measurements on one prompt cannot establish generality. The hint gave no additional benefit. Keep defaults unchanged.

[Process counters](distance-pmu.csv) cover loading and all modes together. The ten event records have equal enabled and running times. No multiplexing was observed. The zero L3 allocation count is inconclusive. The 14.08 billion backend memory-stall counts cannot be attributed to individual modes or translated to DRAM bytes.

### Same-slot predictor

[Replaying the original rule](slot-replay.csv) on conversations 4 and 7 uses the previous two ordered selections at each layer. A prediction requires the same expert in the same slot twice. Any matching slot on the new token counts. Inkling issued 6,038 predictions over 79,872 slot decisions and hit 3,721 times (61.6%). Cascade hit 1,203/2,090 and Qwen4 hit 2,955/4,897. These two models use their native slot counts. The replay resets at conversation boundaries and assumes one line per hint without simulating hash collisions.

The opt-in route-v2 header now checks contiguous expert layout, tensor extent and last row before issuing hints. INK_PRIVATE_BUILD selects a new output directory. Compilation passed. During the separate runtime gate the 8 GiB cgroup accumulated 4,943 high-limit events and the guard stopped loading at 10.59% memory pressure, peak 43.2°C. No OOM kill occurred and no output was measured. The earlier distances were measured with the previous module. Do not promote this change until validated.

## Worker assignment without copying weights

[Replay results](affinity.csv) cover two fixed histories with 48 layers and eight active experts. Each of four logical workers owns two slots. The [scheduler](affinity-plan.h) tracks the previous five positions independently per layer and conversation. When an expert was selected on the previous step and its count meets the threshold, reserve its prior slot if it is selected again. Fill remaining slots in original rank order. Input and output indexes must follow the original routing slots. Invalid or duplicate IDs reject the plan without updating history.

Across 77,568 observed slots after warmup, 30,071 experts repeated from the previous position. Original rank order (policy 0) kept 10,782 on the same worker. Sorting by ID (−1) kept 20,012. Reserving every repeated expert (1) kept all 30,071 by construction. Threshold 3 kept 20,900 and threshold 5 kept 14,306. The proposed and hits columns count prior-step predictions before the new IDs are known. Threshold 5 predicted 7,816 and hit 6,251. The actual assignment waits for confirmed IDs and schedules no speculative computation.

Run `bash affinity-replay.sh FRESH_ABSOLUTE_DIRECTORY` here with H set to the HexEngine lab root and N holding the existing inkling-4 and inkling-7 traces. The C++ harness validates all eight slot indexes per assignment and rejects incomplete traces. No model, cross-conversation state or matrix addresses are retained. This is an offline scheduling prototype. Logical worker retention does not demonstrate cache residency, reduced traffic or faster generation. Test a pinned implementation with context reset, equal work and hardware counters before enabling it.

### Returning after a gap

Run `bash return-replay.sh FRESH_ABSOLUTE_DIRECTORY` with the same H and N. Policy 1 reserves only the previous step. Policy −2 also remembers the last slot of each of 128 experts in each layer. After reserving immediate repeats it assigns returning experts their old slot if available, breaking conflicts by current routing rank. Reset the state for each conversation. Keep the original rank for all tensor addresses.

In [two trace replays](return.csv) both policies retained the exact slot for all 30,071 immediate repeats. Among 41,469 selections seen previously but absent one step ago, exact slot retention rose from 6,922 (16.7%) to 25,818 (62.3%). These counts exclude the first five steps. The five previous replay policies reproduced their stored output. Gaps can be long enough to evict weights. Measure actual stalls and tokens/s before integrating this with a persistent inference scheduler.

### Isolated CPU graph

From the repo root, run `bash benchmarks/slot-graph.sh FRESH_ABSOLUTE_DIRECTORY` with H, N and V1 from the earlier tests. The graph harness owns a routing session with 48 independent layer histories. It resets state between conversations and passes one permutation per step through a private fifth input to both projections. This avoids storing model pointers or conversation state inside a global worker. The experimental CPU module uses the permutation for work assignment and preserves the original indexes for all weights, activations and outputs. Do not load this module with arbitrary graphs.

The [operator comparison](slot-graph.csv) checks the first 12 positions at layers 0, 23 and 47 in each archived trace. Synthetic 256 × 35 matrices cover Q4_0, Q4_K, Q5_0 and Q6_K with one and four workers. Both shared and per-slot inputs matched stock on all 322,560 values. The trace confirms 1,152 scheduled operators. The process mask allowed CPUs 0, 1, 6 and 7. It did not pin individual threads or measure cache hits, model logits or throughput.

### Expiration and predictions

Run `python3 benchmarks/slot-distance.py TRACE4 TRACE7 gaps` or replace gaps with predict under the lab guard. Trace 0 denotes history 4. The [distance bins](slot-gaps.csv) have inclusive upper endpoints. Among 41,469 returning experts after a gap, retaining history through 1, 4, 8, 16 and 128 steps preserved 6,922, 16,600, 21,278, 23,853 and 25,818 exact slots respectively. All immediate repeats retained their slot. No assumption of physical cache lifetime is needed.

The [next-layer predictor](slot-predict.csv) trains on one trace, freezes its counts and tests on the other, then swaps roles. It averages eight conditional probabilities with eight marginal pseudo-observations each. Unfiltered top-one hits were 5,477 of 9,964 versus 4,377 for a layer-specific frequency baseline. At a score threshold of 0.5 it hit 4,690 of 8,120 predictions. This leaves 3,430 potential wasted reads. Keep physical prefetch disabled until a bounded test measures real stall savings.

### What reached the hardware counters

Run `bash benchmarks/slot-profile.sh FRESH_ABSOLUTE_DIRECTORY` and summarize the directory with benchmarks/slot-counter-report.py under the guard. The profile uses the recorded 108 positions at layer 0 of history 7, replayed 32 times on synthetic Q4_K experts with 256 input columns and 512 output rows. ggml strict placement targets CPUs 0, 1, 6 and 7. Capacity weights are 584 and 1024 respectively for the two CPU groups. Session state resets on every pass. Check mode compares one full pass of each policy with stock before timing. All 3,096,576 checked values matched. The timed interval includes scheduling and copying the small graph inputs. The PMU interval starts after model setup and spans the timed loop. Per-thread user counters must run without multiplexing. Bus events cannot be converted directly to DRAM bytes.

| Policy | Assignment | First µs/step | Reverse µs/step |
|---|---|---:|---:|
| 0 | Equal, rank order | 34.65 | 34.70 |
| 1 | Equal, return slots | 34.67 | 34.44 |
| 2 | Weighted, return slots | 28.20 | 28.12 |
| 3 | Weighted, rank order | 27.80 | 28.14 |
| 4 | Dynamic chunks of 128 rows, return slots | 28.05 | 28.35 |
| 5 | Policy 2 with four-row prefetch | 28.23 | 28.56 |
| 6 | Same hint only after three hits in the preceding five positions | 28.51 | 27.89 |

[Hardware counters](slot-profile.csv) show that policy 1 reduced total L2 refills across the two passes from 1,226,064 to 808,913 but left elapsed time nearly unchanged. Policy 3 reduced mean step time about 19% versus policy 0. With the same weighting, return slots and prefetch produced no consistent additional speedup. Policy 4 incurred over six million memory stall cycles per run. Preserve the simple weighted control. A single repeated layer overstates potential cross-token locality. Use independent model histories before adopting any policy.

### Q4_0 regression check

Run `bash benchmarks/slot-quant.sh FRESH_ABSOLUTE_DIRECTORY` followed by slot-counter-report.py with the q40 or q4k subdirectory and the additional argument quant. Both builds use the same test geometry and change only quantization. Mode 7 runs the stock operator. Modes 0 and 3 use direct rank order with equal or capacity-weighted splits. The first diagnostic had unused routing calculations in mode 7. These measurements exclude that work.

| Projection | Stock mean µs | Equal mean µs | Weighted mean µs | Weighted memory stall cycles across both runs |
|---|---:|---:|---:|---:|
| [Q4_0](slot-q40.csv) | 36.19 | 34.28 | 29.87 | 18,176,553 |
| [Q4_K](slot-q4k.csv) | 35.86 | 34.59 | 28.00 | 2,545,824 |

Both weighted operators beat their respective stock controls in both orders. Q4_0 recorded more memory stall cycles than Q4_K here. This does not explain the earlier whole-model regression. Repeat with representative hidden widths and layer transitions before selecting a default. Counters refer to the profiled CPU threads, with kernel events excluded.
