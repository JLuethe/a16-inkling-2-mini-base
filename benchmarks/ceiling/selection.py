"""Replay full CPU logits and routing in the next-token order of each input."""
import json
import sys
from pathlib import Path
import numpy as np
from traffic import replay, here

def evaluate(folder,name):
    lines=(folder/(name+'.log')).read_text().splitlines()
    shape,n,width=lines.pop().split()
    n,width=int(n),int(width)
    assert shape=='shape' and width==200058 and len(lines)==48*n
    visits=list(range(18))+list(range(24,48))+list(range(18,24))
    tokens=[[] for _ in range(n)]
    for index,line in enumerate(lines):
        op,pos,*ids=line.split()
        assert op=='ffn_moe_topk-'+str(visits[index//n]) and int(pos)==index%n
        tokens[int(pos)].append(list(map(int,ids)))
    out=replay(tokens)
    logits=np.fromfile(folder/(name+'.bin'),dtype='<f4').reshape(n,width)
    assert np.isfinite(logits).all()
    best=logits.argmax(axis=1)
    ranks=[]
    budgets=[]
    for previous,current in zip(logits,best[1:]):
        # Break ties by token ID, matching argmax.
        ranks.append(1+int((previous>previous[current]).sum())+
                     int((previous[:current]==previous[current]).sum()))
        top=np.partition(previous,-2)[-2:]
        budgets.append(256 if top[-1]-top[-2]>=2 else 4096)
    out.update(tokens=n,comparisons=len(ranks),misses={k:sum(r>k for r in ranks) for k in (256,1024,4096)},
               adaptive_misses=sum(r>k for r,k in zip(ranks,budgets)),
               adaptive_mean_size=sum(budgets)/len(budgets))
    return out

if __name__=='__main__':
    print(json.dumps({name:evaluate(Path(sys.argv[1]),name)
                      for name in json.loads((here/'inputs.json').read_text())},indent=2))
