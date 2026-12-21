"""Run one guarded, transient native server with the same suffix benchmark prompts."""
import os,sys,time,subprocess,json,socket
from pathlib import Path
from urllib.request import Request,build_opener,ProxyHandler
from urllib.error import URLError

mode=sys.argv[1]
assert mode in ['none','ngram-simple']
d=Path(os.environ['H'])/'local/log'
server=Path(os.environ['V1'])/'build/bin/llama-server'
model=Path('Inkling-2-Mini-Base-Q4_K_M.gguf')
mem=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
assert model.stat().st_size+2*1024**3<mem
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    port=sock.getsockname()[1]
client=build_opener(ProxyHandler({}))
url='http://127.0.0.1:'+str(port)
env={k:v for k,v in os.environ.items() if not k.startswith(('LLAMA_ARG_','GGML_','LD_PRELOAD'))}
env['LD_LIBRARY_PATH']=str(Path('runtime').resolve())+':'+str(server.parent)
args=[str(server),'--offline','--host','127.0.0.1','--port',str(port),'-m',str(model),'--device','none',
      '-ngl','0','-t','4','-tb','4','-c','512','-b','128','-ub','128','--parallel','1',
      '--no-repack','--no-warmup','--spec-type',mode,'--spec-ngram-simple-size-n','4','--spec-ngram-simple-size-m','4']
with (d/f'native-{mode}.jsonl').open('x') as output:
    p=subprocess.Popen(args,env=env,stdout=sys.stderr)
    try:
        for i in range(180):
            if p.poll() is not None:raise RuntimeError('server exited')
            try:
                with client.open(url+'/health',timeout=2) as r:
                    if json.load(r)['status']=='ok':break
            except (URLError,TimeoutError):pass
            time.sleep(.25)
        else:raise TimeoutError('health')
        for idx,prompt in enumerate(Path('benchmarks/spec.txt').read_text().splitlines()):
            body=dict(prompt=prompt,n_predict=64,temperature=0,seed=42,cache_prompt=False,return_tokens=True)
            req=Request(url+'/completion',json.dumps(body).encode(),{'Content-Type':'application/json'})
            start=time.monotonic()
            with client.open(req,timeout=75) as r:response=json.load(r)
            elapsed=time.monotonic()-start
            assert response['tokens'] and response['tokens_predicted']>0
            print(json.dumps(dict(case=idx,seconds=elapsed,tokens=response['tokens'],t=response['timings'])),file=output,flush=True)
    finally:
        if p.poll() is None:p.terminate()
        p.wait(timeout=6)
