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
