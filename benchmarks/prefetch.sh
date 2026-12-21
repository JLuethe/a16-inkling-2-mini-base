#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
d=$H/local
b=$V1/build/bin
run(){ bash "$O/probe-guard.sh" taskset -c 0 "$@"; }
run python3 benchmarks/predict-route.py
INK_PREDICT_BUILD=1 run python3 benchmarks/build-backend.py --route
sed 's/r<(argc==4?2:5)/r<9/
    s/bool route=(r==1||r==4);/int lines[]={0,0,1,4,16,16,4,1,0}; bool route=true; setenv("INK_LINES",std::to_string(lines[r]).c_str(),1);/
    s/example,r,route,steps/example,r,lines[r],steps/
    s/round,route/round,lines/
' benchmarks/route-test.cpp >"$d/prefetch.cpp"
run c++ -O3 -std=c++17 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" "$d/prefetch.cpp" -L"$b" -Wl,-rpath,"$b" -lllama -lggml -lggml-base -o "$d/prefetch"
test ! -e "$d/log/prefetch.err"
bash "$O/probe-guard.sh" env LD_LIBRARY_PATH="$PWD/runtime/predict:$b" taskset -c 6-9 uclampset -m 0 -M 340 "$d/prefetch" Inkling-2-Mini-Base-Q4_K_M.gguf benchmarks/long.txt 32 >"$d/log/prefetch.csv" 2>"$d/log/prefetch.err" || { tail -4 "$d/log/prefetch.err";exit 1; }
tail -1 "$d/log/prefetch.err"
test "$(wc -l <"$d/log/prefetch.csv")" -eq 10
cp "$d/log/prefetch.csv" benchmarks/prefetch.csv
cat benchmarks/prefetch.csv
