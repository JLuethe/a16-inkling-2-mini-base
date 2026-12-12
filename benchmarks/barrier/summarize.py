"""Summarize a barrier trace CSV: per-token time by node, waits, and late workers."""
import csv, sys
import re
raw = list(csv.DictReader(open(sys.argv[1])))
special = {r["key"]: r for r in raw if r["key"].startswith("(") and r["op"] == "NONE"}
merged = {}
for r in raw:
    if r["key"] in special: continue
    k = (re.sub(r"^node_\d+$", "node_*", r["key"]), r["op"])
    if k not in merged: merged[k] = dict(r, key=k[0])
    else:
        m = merged[k]
        for c, v in r.items():
            if c not in ("key", "op", "decode_graphs", "threads"):
                m[c] = str(float(m[c]) + float(v))
rows = list(merged.values())
g = int(rows[0]["decode_graphs"]); nth = int(rows[0]["threads"])
f = lambda r, k: float(r[k]) / g  # ms per decoded token
tot_wall = sum(f(r, "wall_ms") for r in rows); tot_rel = sum(f(r, "release_ms") for r in rows)
tot_wait = sum(f(r, "wait_ms") for r in rows) / nth
print(f"{g} decode graphs, {nth} threads; per token: node wall {tot_wall:.2f} ms, "
      f"barrier release {tot_rel:.2f} ms, mean worker wait {tot_wait:.2f} ms, nodes {sum(float(r['count']) for r in rows)/g:.0f}")
for k, r in special.items():
    print(f"{k}: {float(r['wall_ms'])/int(r['decode_graphs']):.2f} ms/token over {float(r['count'])/int(r['decode_graphs']):.2f} per token")
print(f"{'key':34} {'op':14} {'n/tok':>6} {'wall':>7} {'spread':>7} {'wait/w':>7} {'rel':>6}  most-late")
for r in sorted(rows, key=lambda r: -float(r["wall_ms"]))[:int(sys.argv[2]) if len(sys.argv) > 2 else 25]:
    last = [float(r[f"last_t{t}"]) for t in range(nth)]
    top = sorted(range(nth), key=lambda t: -last[t])[:3]
    print(f"{r['key'][:34]:34} {r['op'][:14]:14} {float(r['count'])/g:6.1f} {f(r,'wall_ms'):7.3f} "
          f"{f(r,'spread_ms'):7.3f} {f(r,'wait_ms')/nth:7.3f} {f(r,'release_ms'):6.3f}  "
          + " ".join(f"t{t}:{100*last[t]/max(1,sum(last)):.0f}%" for t in top))
mm = [r for r in rows if r["op"] in ("MUL_MAT_ID", "MUL_MAT")]
print("late ms/token per thread (all matmuls):",
      " ".join(f"t{t}={sum(f(r, f'late_ms_t{t}') for r in mm):.2f}" for t in range(nth)))
