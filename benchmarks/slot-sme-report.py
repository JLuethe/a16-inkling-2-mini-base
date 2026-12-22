import csv
from pathlib import Path
import sys
from statistics import median
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('trace pair stock_us routed_us changed peak'.split())
for trace in (1,4,7):
    d=Path(sys.argv[1])/f'trace{trace}'
    if (d/'exit').read_text().strip()!='0' or 'q4_K_8x8' not in (d/'log').read_text():
        raise ValueError('reference dispatch')
    with (d/'out').open() as f:
        data=list(csv.DictReader(f))
    if len(data)!=36:
        raise ValueError('incomplete series')
    ratios=[]
    for i,row in enumerate(data):
        a,b=float(row['stock_us']),float(row['routed_us'])
        if int(row['pair'])!=i or int(row['changed']) or float(row['peak'])!=0 or not (0<a<1e6 and 0<b<1e6):
            raise ValueError(row)
        ratios.append(a/b)
        out.writerow([trace,*row.values()])
    print(trace,sum(v>1 for v in ratios),*[round(100*(median(s)-1),2) for s in (ratios,ratios[::2],ratios[1::2])],file=sys.stderr)
