import csv
from pathlib import Path
from statistics import median
import sys

out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('cpu gap pass ns cycles l1_refill l2_refill l2_miss_read l2_allocate bus'.split())
for cpu in (0,6):
    folder=Path(sys.argv[1])/f'cpu{cpu}'
    if (folder/'exit').read_text().strip()!='0':
        raise ValueError('probe incomplete')
    data={}
    with (folder/'out').open() as f:
        for row in csv.DictReader(f):
            trial,gap,step,*counts=map(int,row.values())
            k=gap,step,trial
            if k in data or len(counts)!=7 or min(counts)<0 or min(counts[:2])==0:
                raise ValueError(k)
            data[k]=counts
    gaps=[0,1,4,16,32,64,128,192,256,384,512,768,1024]
    if len(data)!=len(gaps)*42:
        raise ValueError('missing trial')
    for gap in gaps:
        for step in range(2):
            observations=[data[gap,step,i] for i in range(21)]
            out.writerow([cpu,gap,step,*map(median,zip(*observations))])
