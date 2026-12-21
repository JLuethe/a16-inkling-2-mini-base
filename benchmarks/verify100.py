"""Require complete greedy pairs, matching termination and actual routing."""
import csv
import math
from pathlib import Path
import re
import sys


def check(folder,count,steps):
    if (folder/'exit').read_text().strip()!='0':
        raise ValueError('failed run')
    log=(folder/'log').read_text()
    if not re.search(r'^inkling_route [1-9]\d* [1-9]\d* [1-9]\d*$',log,re.M):
        raise ValueError('missing direct route')
    ends=re.findall(r'^end (\d+) (\d+) (-?\d+)$',log,re.M)
    with (folder/'out').open() as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=2*count or len(ends)!=len(rows):
        raise ValueError('incomplete run')
    for j,(row,end) in enumerate(zip(rows,ends)):
        key=str(j//2),str(j%2)
        if (row['case'],row['round'])!=key or end[:2]!=key or row['route']!=key[1]:
            raise ValueError('unpaired run')
        if int(row['tokens'])!=steps or int(row['changed_logits']) or float(row['max_abs'])!=0:
            raise ValueError('length or logit mismatch')
        if not 0<float(row['tok_s'])<math.inf or not -1<=int(end[2])<=steps:
            raise ValueError('bad rate or stop')
        if j%2 and end[2]!=ends[j-1][2]:
            raise ValueError('stop drift')
    print('pairs',count,'scores',count*(steps+1)*200058,'early_stops',sum(e[2]!='-1' for e in ends[::2]))


if __name__=='__main__':
    check(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
