"""Replay the two-observation same-slot prefetch rule on independent conversations."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

out=csv.writer(sys.stdout,lineterminator="\n")
out.writerow("model conversation layers decisions guesses hits wasted_lines".split())
for model in ("cascade","inkling","qwen"):
    for case in (4,7):
        d=Path(sys.argv[1])/f"{model}-{case}"
        assert (d/"exit").read_text().strip()=="0"
        rows=(d/"out").read_text().splitlines()
        label,count,_=rows.pop().split()
        assert label=="shape"
        layers=defaultdict(list)
        decisions=issued=hits=0
        for line in rows:
            layer,pos,*ids=line.split()
            ids=tuple(map(int,ids))
            history=layers[layer]
            assert int(pos)==len(history) and ids and len(set(ids))==len(ids)
            if len(history)>=2:
                a,b=history[-2:]
                assert len(a)==len(b)==len(ids)
                prediction={x for x,y in zip(a,b) if x==y and x>=0}
                decisions+=len(a)
                issued+=len(prediction)
                hits+=len(prediction.intersection(ids))
            history.append(ids)
        assert layers and all(len(v)==int(count) for v in layers.values())
        out.writerow([model,case,len(layers),decisions,issued,hits,issued-hits])
