#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash v14/build.sh kernels
"${CXX:-g++}" -std=c++17 -march=native -O3 -mprefer-vector-width=512 -fopenmp -pthread \
  -DLAMQ_V14 -DLAMQ_V15 -ffp-contract=off -fno-math-errno v13/worker.cpp \
  v14/{base,prompt,xeon,xeprompt,speed}.o opt/io.cpp -l:libjson-c.so.5 -lpcre2-8 -lmvec -o v15/worker.new
mv v15/worker.new v15/worker
