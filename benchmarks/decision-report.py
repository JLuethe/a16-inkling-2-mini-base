"""Compare the independently observed tokens. The prompt supplies generated token 1."""
import os,csv,sys
from pathlib import Path
records={0:[],2:[]}
for row in (Path(os.environ['H'])/'local/log/decision.err').read_text().splitlines():
    if not row.startswith('decision,'):continue
    _,mode,step,call,after,n,accepted,j,_,actual,margin=row.split(',')
    records[int(mode)].append((int(call),int(after),int(n),int(accepted),int(j),int(actual),float(margin)))
assert len(records[0])==63 and len(records[2]) in (63,64)  # discard any bonus beyond the budget
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('token_1based call after_partial proposed accepted batch_offset cpu_id verified_id cpu_margin verified_margin'.split())
for t,(ref,other) in enumerate(zip(records[0],records[2]),2):
    w.writerow([t,*other[:5],ref[5],other[5],ref[6],other[6]])
    if ref[5]!=other[5]:break
