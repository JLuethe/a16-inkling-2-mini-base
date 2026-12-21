"""Compare paired native API results without publishing model text or paths."""
import os,csv,json,sys
from pathlib import Path
d=Path(os.environ['H'])/'local/log'
def read(mode):
    values=[json.loads(r) for r in (d/f'native-{mode}.jsonl').read_text().splitlines()]
    assert len(values)==4
    return values
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('case tokens draft accepted exact base_decode_tps ngram_decode_tps base_request_s ngram_request_s'.split())
for i,(a,b) in enumerate(zip(read('none'),read('ngram-simple'))):
    x,y=a['t'],b['t']
    assert a['case']==b['case']==i and x['cache_n']==y['cache_n']==0
    assert x['prompt_n']==y['prompt_n'] and a['tokens'] and b['tokens']
    w.writerow([i,len(a['tokens']),y.get('draft_n',0),y.get('draft_n_accepted',0),int(a['tokens']==b['tokens']),
        x['predicted_per_second'],y['predicted_per_second'],a['seconds'],b['seconds']])
