# Routing validation on Snapdragon X2

The direct path runs single-token 8-of-128 expert matrix products using upstream vector dots. The route-v2 variant stages IDs once in existing scratch, optionally sorts by physical expert index and assigns 64-row groups with a shared atomic cursor. Results are written to the original slots. The prefetch option reads ahead within each expert row sequence. These are opt-in research modules.

Use the same runtime checkout as build-backend.py. Set H and O to the HexEngine and OpenCL lab roots, respectively, and V1 to the original b12973 Cascade build tree. Use a fresh log directory under H/local/log for new runs. The scripts refuse existing labels.

```sh
bash benchmarks/validate.sh build
bash benchmarks/validate.sh suite50 4 6-9 benchmarks/validation50.txt 4
bash benchmarks/validate.sh story128 4 6-9 benchmarks/long.txt 128
bash benchmarks/validate.sh story512 4 6-9 benchmarks/long.txt 512
bash benchmarks/dynamic.sh
python3 benchmarks/check-suite.py suite50 story128 story512 dynamic{2,4,6,8} ahead4 q40dynamic
```

The first three labels test the original direct module. Each pair starts from an empty state and generates greedily. All 200,058 logits are checked after prefill and after every decode step. The story lengths share one prompt. First EOG of −1 means no end token in the window. The short suite checks fixed lengths even if a model emits an end marker.

The timing screen runs control first and route second. Page faults, clock changes and different CPU capacities confound these individual pairs. Do not select a default from this screen. The eight-worker trial uses cores 0–3 and 6–9. The other trials use consecutive cores starting at 6.

## Findings

The 50 four-step pairs and both longer story runs had zero changed logits. The direct path went from 9.716 to 9.979 tokens/s over 128 decode steps and from 8.957 to 9.211 over 512. Neither reached the 10% target.

For dynamic assignment, six performance cores gave 12.80 to 12.85 tokens/s. The mixed eight-core run fell from 2.79 to 1.52. Keep the workers on one cluster for this shape. The first four-core Q4_K_M and Q4_0 controls were unusually slow. The later prefetch run gave 9.85 to 9.80 on Q4_K_M. Matched warm controls are needed to isolate any effect of read-ahead.

## Upstream scope

A general patch should specialize single-token MUL_MAT_ID after activation conversion, retain quantization-specific vector dot routines and existing scale handling, and partition only requested rows. Keep the generic path for multi-token, reference, noncontiguous, unsupported type and shape cases. Retain tests for duplicate and inactive IDs, strided IDs, broadcast inputs, scaling, expert counts other than 128 and different top-k. This prototype still requires a generalization and a backend operator test before submission.

## Warm dynamic comparison

Build the PMU collector described in the [HexEngine lab](https://github.com/JLuethe/snapdragon-x2-hexengine-lab/blob/main/X2-RUN.md). Run bash benchmarks/warm.sh with build, km and q40, then python3 benchmarks/warm-report.py. The same four performance cores, utilization cap 340 and dynamic ordered route module run both models. Discard round 0, then compare the mean of rounds 1 and 4 with rounds 2 and 3. All logits matched.

| Model | Prose change | Code change | Bus accesses | Memory stall events |
|---|---:|---:|---:|---:|
| Q4_K_M |+0.40%|+0.26%|42,010,947,751|2,405,460,916|
| Q4_0 experts |+0.85%|−0.27%|38,454,338,558|2,184,197,466|

The large cold-control differences disappeared. Q4_0 remains slower in absolute throughput despite fewer counted events. The small code regression does not establish a general regression from this route. Counters span the whole command, including loading, prefill and both routes, and do not measure DRAM bytes or isolate scheduling costs. Peak 41.1°C and 53.1°C respectively.

## Shape-general CPU candidate

The [standalone patch](general.patch) targets 59b7165 and uses GGML_CPU_DIRECT_ID as an opt-in switch. It has no dependency on the Inkling unary patch. The implementation keeps the original single-row dot routines and divides requested rows into 16-row chunks. It accepts one token, 1–16 requested experts and either broadcast or per-expert inputs. Other shapes use the existing implementation.

Run bash benchmarks/general.sh in the routing environment. The checked build inserts a diagnostic only into its private copy and verifies 896 dispatches. [All 896 operator comparisons](general.csv) matched on 172,480 outputs, with 35-row tails, 8/32/128 experts, 1/2/4/8/16 active IDs where supported, Q4_0/Q4_K/Q5_0/Q6_K, one/two workers, optional inactive last ID and optional per-expert scaling. Peak 41.7°C during verification. Cases with one ID intentionally exercise both input constructors even though their shapes coincide.

This candidate is for review. A reproducible warm speed advantage, wider operator coverage and removal of the experimental environment switch are outstanding. No upstream submission.

## Worker placement and predictive reads

The first unpinned mixed-cluster trial was stopped manually after 64 seconds because several workers shared the same small CPU. It yielded no usable timing. Thread masks alone allow this. The following experiment uses ggml's strict affinity option on logical CPUs 0, 1, 6 and 7. The capacity-weighted route publishes each CPU's weight in the existing scratch region before the barrier. Weights 584 and 1024 come from Linux cpu_capacity on this machine. Other CPUs need their own calibration. The static split operates on 16-row chunks and all threads see the same boundaries.

Run these from the repository root after preparing the [routing environment](#routing-validation-on-snapdragon-x2).

```sh
bash benchmarks/weighted.sh
bash benchmarks/pin-long.sh
bash benchmarks/prefetch.sh
python3 benchmarks/pin-report.py
```

On the [16-step test](pin.csv), excluding the first control, equal partitioning averaged 7.629 and weighted partitioning 8.386 tokens/s (+9.91%). This comparison omits the generic implementation.

The separate [cache-line experiment](prefetch.csv) uses four performance cores. Each worker remembers the two most recent expert IDs per assigned slot and matrix, predicting a repeat only when they match. It issues bounded read hints for up to 1, 4 or 16 lines from the predicted first row before inspecting the new routing IDs. No weights are copied. Reversing the sweep gave 10.12–10.16 tokens/s across all trials with identical logits. No meaningful throughput benefit. These timings cannot establish which hints reached DRAM.

The [128-step test](pin-long.csv) adds an unmodified routing control. Mode 0 uses generic routing, 1 equal and 2 weighted. It runs a warmup followed by 0/1/2/2/1/0 on the same story. All logits matched. The two warm runs per mode averaged 8.1250, 7.4806 and 8.1749 tokens/s respectively. Weighted routing recovered the equal split's loss but improved on generic routing by only 0.61%. Peak 54.3°C. No reason to change defaults.

## 100-prompt direct route validation

Run `bash benchmarks/validate100.sh FRESH_ABSOLUTE_DIRECTORY` from the project root with the existing direct CPU module in runtime/route. The script joins the original 50 prompts with [50 additional prompts](additional50.txt), checks uniqueness and validates the guarded output. The model is Inkling-2-Mini-Base-Q4_K_M. Four threads ran on cores 6–9 at utilization clamp 340 with a 24 GiB service limit.

All [100 pairs](suite100.csv) generated matching greedy tokens independently from cleared state. Each of the five score vectors per pair (prefill and four decode steps) had 200,058 entries. All 100,029,000 comparisons were equal and no end marker occurred. The reported direct-route marker was 12 2304 2304. Sampled peak 57.7°C. No memory pressure events. The control ran first in every pair. Use these timings only for diagnosis. Long-form coverage remains a separate task.

## Independent 512-step follow-up

Run `bash benchmarks/validate-long.sh VALIDATED_100_PROMPT_DIRECTORY` with the same build and model. [Two new prompts](long-extra.txt) produced no end markers and zero unequal scores in 205,259,508 comparisons across prefill and 512 decode steps per prompt. Both paths greedily selected their own next tokens. The guard recorded 69.5°C peak, 296.20 seconds elapsed and no cgroup memory events. [Measurements](long-extra.csv) show slower baseline rates than the previous story trial. Each control came first. The direct rates around 9.48 tokens/s need a warmed, counterbalanced comparison before any speed claim.

## Repeated expert IDs

The [revised proposal](direct-id-review.md) falls back to stock for repeated active IDs after the original general draft changed 152 outputs in one additional Q4_0 fixture. The revised private module passed 1,088 comparisons including the new strided and multi-token cases. The previously built runtime/general module was preserved. Use the fresh isolated build described in the proposal to test the correction.
