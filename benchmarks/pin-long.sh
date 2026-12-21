#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
ulimit -f 65536
d=$H/local
b=$V1/build/bin
test ! -e "$d/log/pin-long.err"
test "$(df -B1 --output=avail .|tail -1)" -gt $((20*1024**3+256*1024**2))
export LD_LIBRARY_PATH="$PWD/runtime/weighted:$b"
# Use the pinned pool source from pin.sh, comparing generic, equal and weighted.
sed -e 's/r<5/r<7/' \
    -e 's/bool route=true; if(r==1||r==4)/const int modes[]={0,0,1,2,2,1,0}; bool route=modes[r]!=0; if(modes[r]==2)/' \
    -e 's/example,r,(r==1||r==4),steps/example,r,modes[r],steps/' \
    -e 's/round,weighted/round,mode/' "$d/pin.cpp" >"$d/pin-long.cpp"
bash "$O/probe-guard.sh" taskset -c 0 c++ -O3 -std=c++17 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" "$d/pin-long.cpp" -L"$b" -Wl,-rpath,"$b" -lllama -lggml -lggml-base -lggml-cpu -o "$d/pin-long"
python3 "$H/scripts/guard.py" --stop-c 65 --growth-gib 0 --seconds 240 -- taskset -c 0,1,6,7 uclampset -m 0 -M 340 "$d/pin-long" Inkling-2-Mini-Base-Q4_K_M.gguf benchmarks/long.txt 128 >"$d/log/pin-long.csv" 2>"$d/log/pin-long.err" || { tail -4 "$d/log/pin-long.err";exit 1; }
tail -1 "$d/log/pin-long.err"
grep 'inkling_route' "$d/log/pin-long.err"
test "$(wc -l <"$d/log/pin-long.csv")" -eq 8
cp "$d/log/pin-long.csv" benchmarks/pin-long.csv
cat benchmarks/pin-long.csv
