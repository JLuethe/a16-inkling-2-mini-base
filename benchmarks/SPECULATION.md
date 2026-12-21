# Live suffix speculation

The CPU proposes continuations following a previously seen 2–6 token suffix and verifies them with Inkling itself in a batch. Mode 1 uses depth four. Mode 2 starts at two, adds one on full acceptance and subtracts one on rejection, bounded to 1–6. A rejected suffix is removed from memory. Without partial rollback support, the verifier reconstructs the accepted history. Each mode begins with an independent greedy prefill. The timer starts after the prompt supplies the first token, includes proposal, verification and rebuild time, and ends at EOG or 64 generated tokens.

Run bash benchmarks/spec.sh in the [routing environment](ROUTING.md) with Q4_K_M. Four performance cores, no repacking. [All eight speculative outputs](spec.csv) exactly matched the respective control. One observation of each combination, always baseline first.

| Prompt | Baseline tok/s | Fixed tok/s | Adaptive tok/s | Adaptive accepted | Rebuilds |
|---|---:|---:|---:|---:|---:|
| Prose |9.89|5.61|5.74|31/32|1|
| Code |9.91|2.94|2.92|37/45|3|
| Reasoning |9.85|1.20|1.39|3/15|8|
| Repeated sentence |9.98|11.47|11.85|53/53|0|

The best case was 18.8% faster. Even one rebuild erased the prose benefit. Keep ordinary generation as default. The first wrapper failed during CSV export after a script edit. The complete guarded run was recovered by checking all 12 records and their equality flags. Peak 42.6°C.

## Recurrent rollback fails the gate

An isolated run with INK_SNAPSHOTS=1 requested six recurrent snapshots. The prose cases and fixed coding case matched the corresponding control without reconstruction. Adaptive code generation differed and stopped the run at 43.6°C. No speed claim for that failing result. [Partial observations](spec-rollback-partial.csv) preserve the mismatch. The cause could include batched rounding or state restoration. Compare first divergent logits and post-rejection states before considering this mode. Run python3 benchmarks/spec-report.py to check the saved outcomes.

## First differing decision

The [decision trace](decision.csv) uses the second prompt and a fresh context for each policy via a state clear. Generated token 1 comes from prefill. Later IDs are paired by their position in the actual decision streams, excluding an unused final bonus. At **token 55**, CPU selected ID 68295 with a top-two margin of 0.30011. The verifier selected 69677 with margin 0.01427. This was the third prediction in call 19 after accepting two of six proposals. Call 18 had accepted all six. The mismatch therefore preceded the rollback for call 19. Earlier rollbacks and different batch arithmetic are still potential causes. The trace recorded 52.3°C peak.

Run bash benchmarks/spec-diagnostic.sh then python3 benchmarks/decision-report.py in the same environment. The trace compares the actual emitted predictions and stops reporting at the first mismatch. Timing includes diagnostic overhead.

## Native llama.cpp control

Run bash benchmarks/native.sh none ngram-simple with b12973 followed by python3 benchmarks/native-report.py. The wrapper launches one transient offline CPU-only server per mode on loopback using four performance cores, repacking disabled, n-gram size four and draft length four. Each request uses greedy sampling and no prompt cache. Peak 38.4°C for control, 57.9°C for n-grams. Both servers were stopped after the requests.

All four [native pairs](native.csv) matched token for token. Repetition accepted 50/50 drafts, improving decode from 9.81 to 11.30 tokens/s and request time from 8.14 to 7.29 seconds. Reasoning accepted 1/8 and slowed from 9.85 to 8.31 tokens/s. Prose and code decode changed by less than 1%. Total sequential request time was 31.40 seconds for control and 31.38 for n-grams. Keep ordinary generation as default. Native completion accounting includes the stop token in the reasoning case. Compare only within each harness.

## Offline regression and scheduling

[Three unseen reference texts](replay-text.txt) exercise the same suffix proposer as the live harness. Compile replay-text.cpp using the spec.sh include and library flags. Run with the local Inkling GGUF and replay-text.txt under the guard. This uses vocabulary only, skips tensor loading and seeds each replay with eight IDs. Peak 38.2°C.

[At depth six](replay-text.csv), accepted/proposed counts were 1/20 for prose, 18/47 for code and 11/54 for reasoning. Verifier calls here count groups of reference tokens consumed, including the last partial group. Relative to one call per token the available extra cost per group is accepted divided by calls, respectively 1.79%, 51.43% and 20%. This excludes state rebuilds. The historical measured 64-token prose control took 6.472 s vs 11.147 s adaptive, already over budget despite high acceptance. Separate live draft and verification phase durations remain unavailable.

Run spec-schedule.py for the [illustrative schedules](spec-schedule.csv). Both drafts are assumed to propose the same suffix each round. CPU draft costs 0.1 ms per depth, NPU costs 0.25 plus 0.04 ms per depth, and GPU/CPU verification costs 0.8/1 ms per group. The dual case uses CPU verification, one ticket per draft worker and a 0.05 ms cancellation delay. A busy worker cannot reuse its slot before retirement. Duplicate time counts losing worker service. Bytes cover proposal IDs alone. This is a simulation without device, KV or weight memory measurements.

The offline regression uses just call 19 from decision.csv. The first two verified tokens agree. At token 55 the snapshot path picked 69677 and the CPU picked 68295. The test checks the expected rollback boundary and replacement at first, middle and final rejection. It documents the failure without reproducing the internal recurrent state. Keep snapshot acceleration disabled.

## Separate proposal and verification timing

The archived total times include rollback and rebuild. They cannot identify a depth crossover by themselves. [spec-times.py](spec-times.py) generates an isolated copy from spec.cpp. Compile it as in spec.sh with -Ibenchmarks and a private output path. The generator refuses to overwrite its destination. The binary rejects INK_SNAPSHOTS because of the token 55 failure. Keep full loads suspended pending a memory preflight.

The harness generates an independent greedy reference then checks exactly the same continuation at fixed depths 1–6. INK_REVERSE reverses the order of those six trials. Proposals leave room for the last target token so each method verifies the same number of positions. The clock excludes prompt processing. Verification includes batch construction, target evaluation and argmax. Recovery includes suffix removal or complete rebuild. The total step also includes acceptance and bookkeeping. CSV output is buffered outside the timed loop.

After a successful complete run use python3 benchmarks/spec-cost.py TRACE.csv. For each depth the required mean acceptance equals mean step cost divided by mean serial step cost minus one. Speed ratio includes observed acceptance and recovery. Require both orders, warmups, all expected cases and independent correctness before recommending any depth. The generated binary linked against b12973. A synthetic timing fixture and five rejection tests passed. No new model timings were collected.

## Break-even depth for repetition

[Proposal timing](draft-cost.csv) uses the existing suffix code and saved native continuations. The [replay](draft-cost.cpp) loaded only the vocabulary, verified the two native ID histories agreed through its wrapper, pinned core 6 at clamp 340 and timed seven sets of 512 repetitions after warmup. Peak 37.0°C and 135 MiB cgroup memory. Depth 0 denotes the adaptive schedule. Reproduce with bash benchmarks/draft-cost.sh CASE_DIRECTORY BUILD_PARENT LOG_DIRECTORY under the isolated guard, then python3 benchmarks/depth-fit.py with the resulting CSV in benchmarks/draft-cost.csv.

Only case 3 met the no-rejection condition and matched the archived verifier, offer and acceptance counts in both modes. Prose failed count matching. Code and reasoning required rebuilds. The two eligible [live measurements](spec.csv) used 13 calls for 51 proposals at depth four and 11 calls for 53 adaptive proposals. Every proposal was accepted. The verifier evaluated 64 rows in both schedules. The original loop sometimes consumes the entire remaining budget in a draft, whereas the serial loop evaluates 63 rows. The replay preserves that detail. Native tokens are a proxy because spec.csv did not retain the original IDs.

The live totals were 5.580311 s and 5.399429 s. Draft time in replay was 0.944 and 0.886 microseconds per **whole response**, respectively. Subtracting those estimates leaves 429.25 and 490.86 ms per verification call including bookkeeping. Fitting total verification cost as calls × 90.441 ms + rows × 68.822 ms yields these [estimates](depth-fit.csv) against the measured serial 6.413973 s.

| Fixed proposal depth | Seconds | Interpretation |
|---|---:|---|
| 1 | 7.299 | Below serial throughput |
| 2 | 6.235 | First estimated win, 2.87% headroom |
| 3 | 5.852 | Estimated |
| 4 | 5.580 | Measured anchor |
| 5 | 5.399 | Same call count as adaptive |
| 6 | 5.150 | Extrapolated |

Two anchors determine both coefficients, leaving no independent fit validation. One additional rejection or a small batch-efficiency change could reverse the depth-two result. This estimate concerns the effective verifier including host work on a repeated sentence. No isolated verifier measurement or general depth recommendation follows. Use the separate timer harness for validation after memory clearance.
