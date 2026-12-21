#!/usr/bin/env bash
# Run only under the isolated guard. Arguments are a private case directory, b12973 root and native logs directory.
set -eu
d=$1
b=$2/build/bin
python3 - "$3" >"$d/input" <<'PY'
import json,sys
from pathlib import Path
def ids(mode):
    data=[json.loads(line) for line in (Path(sys.argv[1])/f'native-{mode}.jsonl').read_text().splitlines()]
    assert [r['case'] for r in data]==list(range(4))
    return [r['tokens'] for r in data]
a=ids('none')
assert a==ids('ngram-simple')
for x in a:print(*x)
PY
c++ -O3 -Wall -Werror -std=c++17 -I"$2/llama.cpp/include" -I"$2/llama.cpp/ggml/include" benchmarks/draft-cost.cpp -L"$b" -Wl,-rpath,"$b" -lllama -lggml -lggml-base -o "$d/check"
exec "$d/check" Inkling-2-Mini-Base-Q4_K_M.gguf benchmarks/spec.txt "$d/input"
