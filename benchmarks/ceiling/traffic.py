"""Inkling projection costs and optional routing replay. No model execution."""
import argparse
from collections import OrderedDict
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean

here=Path(__file__).resolve().parent
visits=list(range(6))+3*list(range(6,18))+list(range(18,24))


def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def sizes():
    weights=[0]*24
    for row in read_rows(here/'tensors.csv'):
        if '_exps.' in row['tensor']:
            assert int(row['experts'])==128 and int(row['bytes'])%128==0
            weights[int(row['tensor'].split('.')[1])]+=int(row['bytes'])//128
    assert all(weights)
    return weights


def estimate(trace):
    nodes={r['key']:r for r in read_rows(trace)}
    graphs=int(nodes['(graph-compute)']['decode_graphs'])
    assert all(int(nodes[k]['count'])==graphs*len(visits) for k in ('ffn_moe_down','ffn_moe_gate_up'))
    head=float(nodes['mm q6_K 2304x201024 x1']['wall_ms'])/graphs
    total=float(nodes['(graph-compute)']['wall_ms'])/graphs
    expert=sum(float(nodes[k]['wall_ms']) for k in ('ffn_moe_down','ffn_moe_gate_up'))/graphs
    return dict(graphs=graphs,expert_ms=expert,head_ms=head,graph_ms=total,
                selection_budget_ms={k:head*(1-k/201024) for k in (256,1024,4096)},
                ideal_head_only_speedup=total/(total-head))


def replay(tokens):
    if len(tokens)<2:
        raise ValueError("need at least two tokens")
    for rows in tokens:
        if len(rows)!=48 or any(len(r)!=8 or len(set(r))!=8 or
                                any(type(e)!=int or not 0<=e<128 for e in r) for r in rows):
            raise ValueError("expected 48 visits with 8 distinct expert IDs each")
    def overlap(seq):
        return mean(len(set(x)&set(y))/8 for a,b in zip(seq,seq[1:]) for x,y in zip(a,b))
    shuffled=tokens.copy()
    Random(42).shuffle(shuffled)
    w=sizes()
    avoided={}
    for mib in (8,32,128,512):
        cache=OrderedDict()
        used=hits=0
        for rows in tokens:
            for layer,ids in zip(visits,rows):
                for e in ids:
                    key=(layer,e)
                    if key in cache:
                        cache.move_to_end(key)
                        hits+=w[layer]
                    else:
                        cache[key]=w[layer]
                        used+=w[layer]
                        while used>mib*2**20:
                            used-=cache.popitem(last=False)[1]
        avoided[mib]=hits/len(tokens)
    return dict(overlap=overlap(tokens),shuffled=overlap(shuffled),lru_hit_bytes_per_token=avoided)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--routes',type=Path)
    args=parser.parse_args()
    weights=sizes()
    result={'logical_active_expert_bytes_per_token':sum(weights[i]*8 for i in visits)}
    for name in ('prose','code'):
        result[name]=estimate(here.parent/f'barrier/results/trace-{name}.csv')
    if args.routes:
        result['routing']=replay(json.loads(args.routes.read_text()))
    print(json.dumps(result,indent=2))
