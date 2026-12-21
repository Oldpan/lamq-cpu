#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
CXX=${CXX:-g++}
flags=(-std=c++17 -march=native -O3 -mprefer-vector-width=512 -fopenmp -pthread -DLAMQ_V14)
"$CXX" -c -march=native v11/zen4.S -o v14/base.o
"$CXX" -c -march=native -DPREFILL v11/zen4.S -o v14/prompt.o
"$CXX" -c -march=native -DXEON_LUT v11/zen4.S -o v14/xeon.o
"$CXX" -c -march=native -DXEON_LUT -DPREFILL v11/zen4.S -o v14/xeprompt.o
"$CXX" "${flags[@]}" -fPIC -DDIRECT=1 -DQUAD=1 -ffast-math -c v11/speed.cpp -o v14/speed.o
objs=(v14/{base,prompt,xeon,xeprompt,speed}.o)
if [[ ${1:-} == kernels ]]; then exit 0; fi
"$CXX" "${flags[@]}" -ffp-contract=off -fno-math-errno v13/worker.cpp "${objs[@]}" opt/io.cpp -l:libjson-c.so.5 -lpcre2-8 -lmvec -o v14/worker.new
mv v14/worker.new v14/worker
if [[ ${1:-} == check ]]; then
  "$CXX" -std=c++17 -march=native -O3 v14/check.cpp v14/{base,prompt,xeon,xeprompt}.o -o v14/check
  v14/check
fi
