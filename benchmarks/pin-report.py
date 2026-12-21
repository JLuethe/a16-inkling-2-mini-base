"""Exclude the first sample and check the scheduled order and unchanged logits."""
from pathlib import Path
import csv,statistics
for name,field,steps,order in [
    ('pin','weighted',16,[0,1,0,0,1]),
    ('prefetch','lines',32,[0,0,1,4,16,16,4,1,0]),
    ('pin-long','mode',128,[0,0,1,2,2,1,0])]:
    rows=list(csv.DictReader(Path(__file__).with_name(name+'.csv').open()))
    assert [int(r[field]) for r in rows]==order
    assert all(int(r['round'])==i and int(r['tokens'])==steps and int(r['changed_logits'])==0 for i,r in enumerate(rows))
    speeds={k:statistics.mean(float(r['tok_s']) for r in rows[1:] if int(r[field])==k) for k in sorted(set(order))}
    print(name,[(k,round(v,4),round(100*(v/speeds[0]-1),2)) for k,v in speeds.items()])
