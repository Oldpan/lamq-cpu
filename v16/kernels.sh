#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
test -e v14/base.o || bash v14/build.sh kernels
"${CXX:-g++}" -O3 -march=native -std=c++17 -mprefer-vector-width=512 -fopenmp -pthread \
 -ffast-math -DDIRECT=1 -DQUAD=1 -DLAMQ_V14 v16/kernel.cpp v14/{base,prompt,xeon,xeprompt}.o -o v16/bench-kernel
PIN=1 v16/bench-kernel
