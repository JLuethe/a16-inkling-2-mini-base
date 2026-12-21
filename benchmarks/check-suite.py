"""Accept complete, independently generated pairs only. Write public numerical records."""
from pathlib import Path
import csv,re,os,sys
root=Path(os.environ['H'])/'local/log'
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('label case tokens baseline direct ratio changes peak_c first_eog'.split())
for label in sys.argv[1:]:
    prefix=root/('ink-'+label)
    assert prefix.with_suffix('.ok').exists()
    log=prefix.with_suffix('.err').read_text(errors='replace')
    peak=float(re.search(r'Sampled peak ([\d.]+)',log)[1])
    end={(int(i),int(r)):int(n) for i,r,n in re.findall(r'^end (\d+) (\d+) (-?\d+)$',log,re.M)}
    rows=list(csv.DictReader(prefix.with_suffix('.csv').open()))
    assert len(rows)==len(end) and len(rows)%2==0
    if label.startswith('suite'):assert len(rows)==100
    for i,(a,b) in enumerate(zip(rows[::2],rows[1::2])):
        assert a['case']==b['case']==str(i) and a['route']=='0' and b['route']=='1'
        assert int(a['changed_logits'])==int(b['changed_logits'])==0
        assert a['tokens']==b['tokens'] and end[i,0]==end[i,1]
        out.writerow([label,i,a['tokens'],a['tok_s'],b['tok_s'],round(float(b['tok_s'])/float(a['tok_s']),5),0,peak,end[i,0]])
