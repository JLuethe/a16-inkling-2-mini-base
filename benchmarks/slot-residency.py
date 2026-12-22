import csv
from pathlib import Path
from statistics import median
import sys

out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('cpu gap_experts kib median_ns median_l2_refill'.split())
for cpu in (0,6):
    root=Path(sys.argv[1])/f'cpu{cpu}'
    if (root/'exit').read_text().strip()!='0':
        raise ValueError(root)
    groups={}
    with (root/'out').open() as f:
        for row in csv.DictReader(f):
            i,g,k,t,r=map(int,row.values())
            if k!=g*72 or t<=0 or r<0 or i in groups.setdefault(g,{}):
                raise ValueError(row)
            groups[g][i]=(t,r)
    if sorted(groups)!=[0,1,2,4,8,16,32,64,96,127]:
        raise ValueError('missing gap')
    for g,v in sorted(groups.items()):
        if set(v)!=set(range(31)):
            raise ValueError('missing round')
        out.writerow([cpu,g,g*72,*map(median,zip(*v.values()))])
