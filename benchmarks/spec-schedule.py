"""Offline scheduling model. Inputs are fixed text and synthetic service costs."""
import csv
from pathlib import Path
import sys

root=Path(__file__).parent


def rejected(history,draft,actual):
    # The snapshot contains verified tokens only. Never publish unverified state.
    retained=history.copy()
    for proposal,answer in zip(draft,actual,strict=True):
        if proposal!=answer:
            return retained,answer
        retained.append(answer)
    return retained,None


def regression():
    with (root/'decision.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['call']=='19']
    assert [int(r['token_1based']) for r in rows]==[53,54,55]
    ref=[int(r['cpu_id']) for r in rows]
    got=[int(r['verified_id']) for r in rows]
    assert ref[:2]==got[:2] and ref[2]!=got[2]
    assert rejected([],got,ref)==(ref[:2],68295)
    for pos in (0,2,5):
        h=[2,3,5]
        proposal=list(range(6))
        actual=proposal.copy()
        actual[pos]=99
        assert rejected(h,proposal,actual)==(h+proposal[:pos],99)
        assert h==[2,3,5]


def race(cpu,npu,verify,cancel):
    # Capacity one per worker. An old ticket must retire before the next launch.
    cpu_free=npu_free=ready=waste=0
    for a,b,v in zip(cpu,npu,verify,strict=True):
        assert min(a,b,v,cancel)>=0
        ca=max(ready,cpu_free)
        nb=max(ready,npu_free)
        win=min(ca+a,nb+b)
        cpu_free=min(ca+a,win+cancel) if ca<win else ca
        npu_free=min(nb+b,win+cancel) if nb<win else nb
        waste+=max(0,npu_free-nb) if win==ca+a else max(0,cpu_free-ca)
        ready=win+v
    return max(ready,cpu_free,npu_free),waste


def main():
    regression()
    assert race([2,2],[5,5],[1,1],0)==(6,4)
    assert race([2,2],[5,5],[1,1],10)==(6,5)
    assert race([2,2],[4,5],[1,1],10)==(9,9)
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('domain depth max_extra_pct cpu_gpu_ms npu_cpu_ms dual_ms duplicate_ms dual_token_bytes'.split())
    with (root/'replay-text.csv').open() as f:
        for row in csv.DictReader(f):
            depth,n,calls,issued,accepted,rejected_calls=map(int,list(row.values())[1:])
            assert calls+accepted==n
            # Assumed same proposals. No neural draft performance inferred.
            cpu=[.1*depth]*calls
            npu=[.25+.04*depth]*calls
            target=[1.0]*calls
            dual,waste=race(cpu,npu,target,.05)
            out.writerow([row['domain'],depth,round(100*accepted/calls,3),
                          round(sum(cpu)+calls*.8,3),round(sum(npu)+calls,3),
                          round(dual,3),round(waste,3),2*depth*4])


if __name__=='__main__':
    main()
