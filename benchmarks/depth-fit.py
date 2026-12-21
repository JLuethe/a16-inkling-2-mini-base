"""Estimate a crossover only on the zero-rejection repetition case."""
import csv
from pathlib import Path
import sys

base = Path(__file__).parent


def read(file, key):
    with (base/file).open() as f:
        data = [r for r in csv.DictReader(f) if r['case']=='3']
    rows = {int(r[key]): r for r in data}
    if len(rows)!=len(data):
        raise ValueError("duplicate case")
    return rows


runs = read('spec.csv','mode')
draft = read('draft-cost.csv','depth')
if set(runs)!=set(range(3)) or set(draft)!=set(range(7)):
    raise ValueError("missing mode")
for mode,r in runs.items():
    if (r['tokens'],r['exact'],r['rebuilds']) != ('64','1','0'):
        raise ValueError("ineligible timing")
    if mode:
        d = draft[4 if mode==1 else 0]
        if (r['verifier_calls'],r['proposed'],r['accepted']) != (d['calls'],d['offered'],d['accepted']):
            raise ValueError("replay mismatch")
for r in draft.values():
    if r['rejected']!='0' or r['accepted']!=r['offered'] or int(r['calls'])+int(r['offered']) not in (63,64):
        raise ValueError("requires complete repetition without rollback")


def seconds(row, column='median_ns'):
    return int(row['calls'])*float(row[column])*1e-9


def solve(t4, adaptive):
    # Both measured speculative schedules evaluated 64 rows including the last partial group.
    for d in (4,0):
        if int(draft[d]['calls'])+int(draft[d]['offered'])!=64:
            raise ValueError("unequal row counts")
    overhead = (t4-adaptive)/(int(draft[4]['calls'])-int(draft[0]['calls']))
    marginal = (t4-overhead*int(draft[4]['calls']))/64
    if min(overhead,marginal)<=0:
        raise ValueError("non-positive fit")
    return overhead,marginal


serial, fixed, adaptive = [float(runs[m]['seconds']) for m in range(3)]
a,b = solve(fixed-seconds(draft[4]), adaptive-seconds(draft[0]))
print(f"effective cost per group {1000*a:.6f} ms, per row {1000*b:.6f} ms",file=sys.stderr)
writer = csv.writer(sys.stdout,lineterminator='\n')
writer.writerow('depth calls rows draft_us estimated_total_s ratio_vs_serial headroom_pct'.split())
for depth in range(1,7):
    d = draft[depth]
    calls = int(d['calls'])
    rows = calls+int(d['offered'])
    estimate = seconds(d) + a*calls + b*rows
    writer.writerow([depth,calls,rows,seconds(d)*1e6,estimate,serial/estimate,100*(serial/estimate-1)])
