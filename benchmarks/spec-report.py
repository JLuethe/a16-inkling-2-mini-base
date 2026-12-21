"""Validate the paired suffix speculation experiments and summarize accepted tokens."""
from pathlib import Path
import csv
root=Path(__file__).parent
print("snapshots,domain,mode,exact,accepted,proposed,rebuilds,baseline_tps,spec_tps,ratio")
for path in ('spec.csv','spec-rollback-partial.csv'):
    records=list(csv.DictReader((root/path).open()))
    if path=='spec.csv':
        assert len(records)==12 and all(r['exact']=='1' for r in records)
    else:
        assert len(records)==6 and records[-1]['exact']=='0'
        assert all(r['exact']=='1' for r in records[:-1])
    for i,domain in enumerate(('prose','code','reasoning','repeat')):
        if i*3>=len(records):break
        control,*experiments=records[i*3:i*3+3]
        assert control['mode']=='0' and control['case']==str(i)
        for mode,r in enumerate(experiments,1):
            assert r['case']==str(i) and r['mode']==str(mode)
            assert int(r['accepted'])<=int(r['proposed']) and r['tokens']==control['tokens']
            ratio=float(r['tok_s'])/float(control['tok_s'])
            print(int(path!='spec.csv'),domain,mode,r['exact'],r['accepted'],r['proposed'],r['rebuilds'],
                  control['tok_s'],r['tok_s'],round(ratio,5) if r['exact']=='1' else '',sep=',')
