import csv
from statistics import median
from pathlib import Path
groups={}
import sys
with Path(sys.argv[1] if len(sys.argv)>1 else 'benchmarks/direct-warm.csv').open() as f:
    for row in csv.DictReader(f):
        key=row['type'],int(row['width'])
        ratios=groups.setdefault(key,[])
        a,b=float(row['stock_us']),float(row['direct_us'])
        if int(row['pair'])!=len(ratios) or row['changed']!='0' or not (0<a<1e6 and 0<b<1e6):
            raise ValueError(row)
        ratios.append(a/b)
if len(groups)!=4 or any(len(g)!=12 for g in groups.values()):
    raise ValueError('missing groups')
for key,r in groups.items():
    print(*key,sum(x>1 for x in r),*[round(median(x),4) for x in [r,r[1::2],r[::2]]])
