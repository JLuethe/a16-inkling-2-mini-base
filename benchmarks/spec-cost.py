"""Estimate break-even accepted tokens per verification including recovery."""
import csv
import sys
from collections import defaultdict


def analyze(rows):
    groups = defaultdict(list)
    for row in rows:
        case, depth, call, offered, good, draft, verify, recovery, step, exact = map(int, row)
        batch = groups[case, depth]
        if not (case >= 0 and call == len(batch)+1 and exact == 1 and 0 <= good <= offered <= depth <= 6
                and min(draft, recovery) >= 0 and verify > 0 and draft+verify+recovery <= step):
            raise ValueError("invalid or divergent timing")
        batch.append((good,draft,verify,recovery,step))
    if not groups:
        raise ValueError("empty input")
    result = []
    for case in range(max(c for c,d in groups)+1):
        control = groups[case,0]
        if not control:
            raise ValueError("missing serial control")
        serial = sum(x[-1] for x in control)/len(control)
        for depth in range(7):
            samples = groups[case,depth]
            n = len(samples)
            if n + sum(x[0] for x in samples) != len(control):
                raise ValueError("incomplete or unequal histories")
            good,draft,verify,recovery,step = [sum(col)/n for col in zip(*samples)]
            result.append([case,depth,n,draft,verify,recovery,step,good,step/serial-1,
                           (1+good)*serial/step])
    return result


if __name__ == '__main__':
    with open(sys.argv[1]) as f:
        rows = csv.reader(f)
        if next(rows) != 'case depth call offered accepted draft_ns verify_ns recovery_ns step_ns exact'.split():
            raise ValueError("unknown schema")
        data = analyze(rows)
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('case depth calls draft_ns verify_ns recovery_ns step_ns accepted needed speed_ratio'.split())
    out.writerows(data)
