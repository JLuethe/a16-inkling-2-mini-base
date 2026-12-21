#!/usr/bin/env bash
set -euo pipefail
INK_WEIGHTED_BUILD=1 bash "$O/probe-guard.sh" taskset -c 0 python3 benchmarks/build-backend.py --route-v2
bash benchmarks/pin.sh
