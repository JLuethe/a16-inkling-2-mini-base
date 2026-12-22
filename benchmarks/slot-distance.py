"""Replay finite expert history and conditional predictions across two traces."""
from collections import Counter, defaultdict
import csv
import sys
from pathlib import Path


def read(path):
    result=defaultdict(list)
    complete=False
    for line in Path(path).read_text().splitlines():
        if complete:
            raise ValueError('data past footer')
        name,pos,*ids=line.split()
        if name=='shape':
            complete=ids==['200058'] and set(result)==set(range(48)) and all(len(v)==int(pos) for v in result.values())
            continue
        i=int(name.removeprefix('ffn_moe_topk-'))
        ids=tuple(map(int,ids))
        if len(result[i])!=int(pos) or len(set(ids))!=8 or len(ids)!=8 or not 0<=min(ids)<=max(ids)<128:
            raise ValueError('bad trace')
        result[i].append(ids)
    if not complete:
        raise ValueError('missing footer')
    return result


def replay(trace,ttl):
    total=Counter()
    kept=Counter()
    for seq in trace.values():
        last={}
        for pos,ids in enumerate(seq):
            order=[None]*8
            for immediate in (True,False):
                for expert in ids:
                    if expert not in last:
                        continue
                    step,slot=last[expert]
                    gap=pos-step
                    if gap<=ttl and (gap==1)==immediate and order[slot] is None:
                        order[slot]=expert
            remaining=iter(e for e in ids if e not in order)
            order=[e if e is not None else next(remaining) for e in order]
            if sorted(order)!=sorted(ids):
                raise ValueError('invalid assignment')
            for slot,e in enumerate(order):
                if e in last and pos>=5:
                    step,prior=last[e]
                    gap=pos-step
                    group=next(x for x in (1,2,4,8,16,32,128) if gap<=x)
                    total[group]+=1
                    kept[group]+=prior==slot
                last[e]=(pos,slot)
    return total,kept


def predict(train,test):
    for layer in range(47):
        seen=Counter()
        count=defaultdict(Counter)
        marginal=Counter()
        for ids,target in zip(train[layer],train[layer+1]):
            marginal.update(target)
            for e in ids:
                seen[e]+=1
                count[e].update(target)
        common=min(marginal,key=lambda x:(-marginal[x],x))
        for ids,target in zip(test[layer],test[layer+1]):
            scores={x:sum((count[e][x]+8*marginal[x]/len(train[layer]))/(seen[e]+8) for e in ids)/8
                    for x in marginal}
            top=min(scores,key=lambda x:(-scores[x],x))
            yield scores[top],top in target,common in target


if __name__=='__main__':
    train,test=map(read,sys.argv[1:3])
    out=csv.writer(sys.stdout,lineterminator='\n')
    if sys.argv[3]=='gaps':
        out.writerow('trace ttl gap_upper selections retained'.split())
        for j,t in enumerate((train,test)):
            for ttl in (1,2,4,8,16,128):
                total,kept=replay(t,ttl)
                for gap in sorted(total):
                    out.writerow([j,ttl,gap,total[gap],kept[gap]])
    else:
        out.writerow('train test cutoff proposed correct marginal total'.split())
        for j,(a,b) in enumerate(((train,test),(test,train))):
            rows=list(predict(a,b))
            for cutoff in (0,.1,.15,.2,.25,.3,.4,.5):
                selected=[r for r in rows if r[0]>=cutoff]
                out.writerow([j,1-j,cutoff,len(selected),sum(r[1] for r in selected),
                              sum(r[2] for r in selected),len(rows)])
