"""Summarize the paired CPU-only repetition control, preserving each depth trial."""
import csv
from pathlib import Path
from runpy import run_path
from statistics import median
import sys

analyze=run_path(str(Path(__file__).with_name("spec-cost.py")))["analyze"]
root=Path(sys.argv[1])
out=csv.writer(sys.stdout,lineterminator="\n")
out.writerow("depth calls offered accepted median_draft_ns_call median_verify_ms_call median_step_ms_call min_ratio median_ratio max_ratio".split())
records=[]
for label in "abcd":
    with (root/f"{label}.csv").open() as file:
        reader=csv.reader(file)
        header=next(reader)
        assert header=="case depth call offered accepted draft_ns verify_ns recovery_ns step_ns exact".split()
        data=list(reader)
    order=list(dict.fromkeys(int(r[1]) for r in data))
    assert order==([0,1,2,3,4,5,6] if label in "ad" else [0,6,5,4,3,2,1])
    summary=analyze(data)
    assert len(summary)==7 and summary[0][2]==63
    records.append((data,summary))
for depth in range(7):
    trials=[s[depth] for _,s in records]
    decisions=[[(r[3],r[4]) for r in data if int(r[1])==depth] for data,_ in records]
    assert all(d==decisions[0] for d in decisions)
    proposed=sum(int(o) for o,a in decisions[0])
    good=sum(int(a) for o,a in decisions[0])
    speed=[t[-1] for t in trials]
    out.writerow([depth,trials[0][2],proposed,good,median(t[3] for t in trials),
                  median(t[4] for t in trials)/1e6, median(t[6] for t in trials)/1e6,
                  min(speed),median(speed),max(speed)])
