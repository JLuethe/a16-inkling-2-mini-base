from runpy import run_path

analyze = run_path('benchmarks/spec-cost.py')['analyze']
rows = [[0,0,i,0,0,0,90,0,100,1] for i in range(1,7)]
rows.extend([0,d,i,1,1,5,120,0,150,1] for d in range(1,7) for i in range(1,4))
result = analyze(rows)
assert len(result)==7 and result[-1][-3:]==[1,0.5,4/3]
for bad in (rows[:-1], rows[6:], rows+rows[-1:], rows[:-1]+[rows[-1][:-1]+[0]],
            rows[:-1]+[rows[-1][:-2]+[100,1]]):
    try:
        analyze(bad)
    except ValueError:
        continue
    raise AssertionError("accepted malformed trial")
print("break-even fixture and five rejection checks passed")
