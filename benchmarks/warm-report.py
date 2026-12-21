"""Remove each prompt's cold round, retain balanced route/control/control/route pairs."""
import csv,statistics
from pathlib import Path
root=Path(__file__).parent
for label in ['km','q40']:
    rows=list(csv.DictReader((root/(label+'-warm.csv')).open()))
    assert len(rows)==10 and all(r['changed_logits']=='0' and r['tokens']=='32' for r in rows)
    for i in range(2):
        group=rows[i*5:i*5+5]
        assert [int(r['route']) for r in group]==[0,1,0,0,1]
        assert all(int(r['round'])==j and int(r['case'])==i for j,r in enumerate(group))
        c,d=[statistics.mean(float(r['tok_s']) for r in group[1:] if int(r['route'])==k) for k in [0,1]]
        print(label,i,round(c,4),round(d,4),round(100*(d/c-1),3))
    events={r['event']:int(r['estimated_count']) for r in csv.DictReader((root/(label+'-counters.csv')).open())}
    print(label,events['bus_access'],events['stall_backend_mem'])
