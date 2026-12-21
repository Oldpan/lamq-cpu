#!/usr/bin/env bash
# Requires bash v13/build.sh and bash v14/build.sh first.
set -euo pipefail
cd "$(dirname "$0")/.."
cxx=${CXX:-g++}
common=(-std=c++17 -O3 -march=native -mprefer-vector-width=512 -fopenmp -pthread -ffp-contract=off -fno-math-errno -DLAMQ_TRACE_TARGET)
src=(v13/worker.cpp opt/io.cpp -l:libjson-c.so.5 -lpcre2-8 -lmvec)
"$cxx" "${common[@]}" v11/{speed,zen4,prompt}.o "${src[@]}" -o v14/trace13
"$cxx" "${common[@]}" -DLAMQ_V14 v14/{speed,base,prompt,xeon,xeprompt}.o "${src[@]}" -o v14/trace14
TRACE_TARGET=1 V13_BIN=v14/trace13 V14_BIN=v14/trace14 ROUNDS=1 WARM=0 \
  VARIANTS=v13,v14 node v14/bench.mjs
