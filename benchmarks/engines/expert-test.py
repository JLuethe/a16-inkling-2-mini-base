"""Benchmark the resident expert split, then compare logits along matching prefixes."""
import array
import csv
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
from bandwidth import cool

here = Path(__file__).resolve().parent
root = here.parents[1]
work, output = (Path(p).resolve() for p in sys.argv[1:3])
output.mkdir(exist_ok=True, parents=True)
env = os.environ | dict(INKLING_GUARD_GPU='1', EXPERT_MODEL=str(root/'Inkling-2-Mini-Base-Q4_K_M.gguf'),
                        EXPERT_SPV=str(work/'expert.spv'))
if subprocess.check_output(['powerprofilesctl','get'], text=True).strip() != 'balanced':
    sys.exit('Balanced required')
if '--audit-only' not in sys.argv:
    cool()
    with (output/'latency.csv').open('w') as f:
        subprocess.run([sys.executable,root/'benchmarks/guard.py','--require-ac',work/f'latency-{time.time_ns()}.csv',
                        'uclampset','-m','0','-M','640','taskset','-c','6-17',work/'latency',work/'latency.spv'],env=env,stdout=f,check=True)
def measure(mode,prompt,audit):
    cool()
    label=f'engine-{mode}-{prompt}'+('-audit' if audit else '')
    runenv=env.copy()
    cmd=[sys.executable,root/'benchmarks/compare.py',label,'--lib',root/'runtime','--cap','640',
         '--tokens','8' if audit else '32','--prompt',prompt]
    if mode=='split' or audit: cmd.extend(['--preload',work/'expert.so'])
    if audit:
        runenv['EXPERT_LOGITS']=str(work/f'{label}-{time.time_ns()}.bin')
        if mode=='cpu': runenv['EXPERT_AUDIT_ONLY']='1'
    p=subprocess.run(cmd,env=runenv)
    path=sorted((root/'benchmarks/runs').glob('*-'+label))[-1]
    result=json.loads((path/'result.json').read_text())
    if p.returncode:
        raise RuntimeError(f'{label} failed; inspect {path}/timing.log')
    if mode == 'split':
        count = re.search(r'expert GPU submissions=(\d+)', (path/'timing.log').read_text())
        if count is None or int(count[1]) == 0:
            raise RuntimeError('split not invoked')
    return result, runenv.get('EXPERT_LOGITS')
if '--audit-only' not in sys.argv:
    with (output/'expert.csv').open('w') as f:
        wr=csv.writer(f);wr.writerow(['prompt','mode','decode_tps','prompt_tps','output_sha256','peak_c'])
        for prompt,order in [('prose',['cpu','split']),('code',['split','cpu']),('science',['cpu','split'])]:
            for mode in order:
                r,_=measure(mode,prompt,False)
                wr.writerow([prompt,mode,r['tokens_per_s']['eval'],r['tokens_per_s']['prompt eval'],r['output_sha256'],r['peak_cpu_gpu_c']]);f.flush()
with (output/'logits.csv').open('w') as f:
    wr=csv.writer(f);wr.writerow(['prompt','matched_graph','input_token','relative_rms','max_abs','same_argmax'])
    for prompt in ['prose','code','science']:
        paths=[measure(mode,prompt,True)[1] for mode in ['cpu','split']]
        with open(paths[0],'rb') as left,open(paths[1],'rb') as right:
            for i in range(8):
                a,b=left.read(4),right.read(4)
                if not a or a!=b:
                    if i<2:raise RuntimeError(f"no aligned decode graph for {prompt}")
                    break
                x,y=array.array('f'),array.array('f')
                x.fromfile(left,200058);y.fromfile(right,200058)
                if i==0:continue  # CLI warmup uses an empty context
                err=[v-w for v,w in zip(x,y)]
                rms=(sum(d*d for d in err)/sum(v*v for v in x))**.5
                wr.writerow([prompt,i,struct.unpack('i',a)[0],rms,max(map(abs,err)),x.index(max(x))==y.index(max(y))]);f.flush()
                if x.index(max(x))!=y.index(max(y)):break
