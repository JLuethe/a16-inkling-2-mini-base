#!/usr/bin/env bash
# Alternate untraced and traced 160-token fast completions (cap 640) per prompt,
# waiting for CPU sensors to reach 64 °C or below before each run.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=benchmarks/barrier/results
mkdir -p "$out"
cool() {
    python3 - <<'PY'
import sys, time
sys.path.insert(0, "benchmarks")
from guard import read_peak, THERMAL
s = [(p.joinpath("type").read_text().strip(), p / "temp") for p in THERMAL.glob("thermal_zone*")
     if p.joinpath("type").read_text().startswith(("cpu-", "cpullc"))]
while read_peak(s)[0] > 64000:
    time.sleep(2)
PY
}
for prompt in "${@:-prose code science}"; do
    for prompt1 in $prompt; do
        cool; python3 benchmarks/compare.py bt-control-$prompt1 --lib runtime --cap 640 --tokens 160 --prompt $prompt1
        cool; INKLING_BARRIER_TRACE="$PWD/$out/trace-$prompt1.csv" \
            python3 benchmarks/compare.py bt-trace-$prompt1 --lib runtime-trace --cap 640 --tokens 160 --prompt $prompt1
    done
done
