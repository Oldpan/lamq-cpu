#!/bin/bash
set -euo pipefail
bash "$(dirname "$0")/build-vision.sh"
cd "$(dirname "$0")/.."
bash v11/build.sh kernels
g++ -std=c++17 -O3 -march=native -mprefer-vector-width=512 -fopenmp -pthread -ffp-contract=off -fno-math-errno v13/worker.cpp v11/speed.o v11/zen4.o v11/prompt.o opt/io.cpp -l:libjson-c.so.5 -lpcre2-8 -lmvec -o v13/worker.new
mv v13/worker.new v13/worker
