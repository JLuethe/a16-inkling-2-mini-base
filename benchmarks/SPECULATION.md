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

## Measured depth crossover on the Llama 3.2 1B Q4_0 CPU control

[Four paired repetitions](depth-1b/summary.csv) used the last prompt of spec.txt, asking for ten repeated sentences. After a warmup, each process generated a serial reference followed by independent 64-token greedy runs at all six depths. Orders were ascending, descending, descending, ascending. All 24 speculative continuations matched their serial reference. Every offered token was accepted. The [summary script](depth-summary.py) checks identical decisions across orders. A call processes the current target token plus zero or more proposals. The first output comes from prefill and the final output requires no further verification.

| Draft depth | Mean verifier ms per call, median across trials | Median speed ratio vs serial | Range |
|---:|---:|---:|---:|
| 0 | 26.46 | 1.000 | — |
| 1 | 34.41 | 1.514 | 1.510–1.522 |
| 2 | 74.91 | 1.059 | 1.058–1.067 |
| 3 | 67.44 | 1.545 | 1.539–1.561 |
| 4 | 118.42 | 1.084 | 1.081–1.089 |
| 5 | 96.64 | 1.569 | 1.565–1.577 |
| 6 | 170.02 | 1.090 | 1.088–1.095 |

One proposal already cleared break-even on this prompt. At depth one the requirement was about 0.30 accepted proposals per call and the observed mean was 31/32. At depth five the corresponding figures were 2.65 and 52/11. Mean draft costs across speculative settings had medians of 117–156 ns per call, near timer overhead. Ratios include proposal, verification and recovery as timed by the harness. They exclude prefill, loading and printing.

The odd depths frequently produced even verification widths. The [pinned CPU dispatch](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/ggml/src/ggml-cpu/ggml-cpu.c#L1546-L1555) can fall back to one row for odd widths. This is consistent with the timing pattern. No kernel counters were recorded. The variation also cautions against treating a linear estimate on Inkling as reliable at unmeasured depths.

For reproduction use b12973, cores 6–9, four threads, utilization cap 340, CPU only, no repacking, the generated spec-times binary, the 1B Q4_0 control and a file containing only the fourth line of spec.txt. Use INK_REVERSE=1 for b and c only. Run in isolated services with 4 GiB ceiling, 1 GiB storage budget and 70 s timeout per process. Peak across the four trials was 50.9°C.

### Accuracy stop on a separate input

The [single mixed-input check](depth-1b/mixed-partial.csv) used the first three prompts in order. Prose and code matched their references through all six depths. On the reasoning prompt, depth one disagreed with the independent serial continuation after 52 verification calls and 11 accepted proposals in total. The equality check aborted the process (guarded exit 250, peak 48.2°C, no memory pressure events). The per-call exact column reflects whole-response equality. The first divergent position was not recorded. Higher reasoning depths were never reached. Exclude the interrupted run from speed comparisons and keep speculation disabled by default.

### Why a rejected row mattered

The [teacher-forced diagnostic](branch-check.py) freezes the CPU continuation and checks each decision on the same history. In [the reasoning trace](depth-1b/branch.csv), policy 0 disagreed only at one-based token 24 (ID 9855 versus 79164). The first rejected proposal at call 7 had already changed the winning margin at token 9 from 0.1421 to 0.1648. The next rejection came after token 24. Policy 3 changed the IDs of rejected proposals while keeping the batch shape. The observed margins and winners were identical to policy 0. Policy 1 evaluated one row at a time. Policy 2 used the serial reference to omit rejected proposals in advance. Both matched all 63 winners. Policy 2 is an oracle for diagnosis only. These tests implicate how the retained state was computed in a two-row batch. They cannot identify the responsible kernel.

[An isolated depth-one change](reject-replay.py) removes both rows after a rejection and recomputes the committed token alone. [Independent greedy continuations](depth-1b/reject.csv) then matched all four 64-token references. The reasoning case accepted 15 of 21 proposals and spent 160.5 ms in recovery. This was one correctness run at 38.2°C. The prose case spent 54 ms in recovery and ran slower than serial. Retain the serial default pending wider testing. The experiment requires arbitrary suffix removal and does not establish recurrent Inkling correctness.

Generate each diagnostic with python3 benchmarks/branch-check.py NEW_SOURCE or python3 benchmarks/reject-replay.py NEW_SOURCE. Compile like spec-times.py. Use the same CPU-only 1B control with the full spec.txt, no snapshots, four threads and the isolated guard. The branch diagnostic reads the third prompt and the replay check evaluates all four. The 44.4°C branch run used identical serial prefixes throughout.
