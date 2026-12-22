"""Require the four strict workers to have active counters and no multiplexing."""
import csv
from collections import Counter
from pathlib import Path
import sys

d=Path(sys.argv[1])
out=csv.writer(sys.stdout,lineterminator='\n')
events='cpu_cycles l1d_cache l1d_cache_refill l2d_cache l2d_cache_refill stall_backend_mem bus_access'.split()
out.writerow(['run','policy','steps','us_per_step',*events])
quant=len(sys.argv)>2
for policy in ((0,3) if quant else range(7)):
    if (d/f'check-{policy}'/'exit').read_text().strip()!='0':
        raise ValueError('verification failed')
for label in (('a7','a0','a3','b3','b0','b7') if quant else ('a0','a1','a2','a3','a4','a5','a6','b6','b5','b4','b3','b2','b1','b0')):
    folder=d/label
    if (folder/'exit').read_text().strip()!='0':
        raise ValueError('timing failed')
    policy,steps,us=(folder/'out').read_text().strip().split(',')
    if policy!=label[1] or int(steps)!=3456:
        raise ValueError('wrong trace')
    counters=Counter()
    active=Counter()
    with (folder/'pmu.csv').open() as f:
        for row in csv.DictReader(f):
            if row['enabled_ns']!=row['running_ns']:
                raise ValueError('multiplexed sample')
            counters[row['event']]+=int(row['raw'])
            if int(row['running_ns'])>0:
                active[row['event']]+=1
    if any(active[e]!=4 for e in events):
        raise ValueError(active)
    out.writerow([label,policy,steps,us,*(counters[k] for k in events)])
