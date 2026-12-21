"""Fixed-text route predictions. Fit on conversation 1, evaluate 4 and 7 separately."""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path


def read(folder):
    assert (folder/'exit').read_text().strip() == '0'
    lines = (folder/'out').read_text().splitlines()
    marker, n, _ = lines.pop().split()
    assert marker == 'shape'
    layers = defaultdict(list)
    for row in lines:
        name, pos, *ids = row.split()
        seq = layers[int(name.removeprefix('ffn_moe_topk-'))]
        assert int(pos) == len(seq) and ids and len(ids) == len(set(ids))
        seq.append(set(map(int, ids)))
    assert layers and all(len(seq) == int(n) for seq in layers.values())
    return layers


def score(seq, frequency, horizon, threshold):
    hits = issued = slots = overlap = 0
    count = Counter()
    for i, active in enumerate(seq[:-horizon]):
        count.update(active)
        if i >= 4:
            common = set(frequency.most_common(1)[0][:1])
            if threshold == 0:
                guess = common
            else:
                candidates = [x for x in active if count[x] >= threshold]
                guess = {max(candidates, key=lambda x: (count[x], -x))} if candidates else set()
            future = seq[i+horizon]
            slots += 1
            issued += len(guess)
            hits += len(guess & future)
            overlap += len(active & future) / len(active)
        if i >= 4:
            count.subtract(seq[i-4])
    return slots, issued, hits, (issued-hits)*64, overlap


def main(root):
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('model prompt layer horizon threshold slots issued hits wasted_bytes overlap_sum'.split())
    for model in ['cascade','inkling','qwen']:
        train = read(root/(model+'-1'))
        for prompt in [4,7]:
            test = read(root/f'{model}-{prompt}')
            assert test.keys() == train.keys()
            for layer, seq in test.items():
                prior = Counter(x for row in train[layer] for x in sorted(row))
                for h in [1,2,4]:
                    for t in [0,1,3,5]:
                        writer.writerow([model,prompt,layer,h,t,*score(seq,prior,h,t)])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
