#!/bin/bash
set -eu
cd "$(dirname "$0")"
lib=${DNNL:-$(ldconfig -p | awk '/libdnnl\.so/ && !x {print $NF; x=1}')}
test -n "$lib" || { echo "oneDNN library required (set DNNL)";exit 2; }
g++ -std=c++17 -march=native -mprefer-vector-width=512 -O3 -fopenmp -ffunction-sections -fdata-sections -Wl,--gc-sections -fno-math-errno vit.cpp "$lib" -l:libjson-c.so.5 -o vit
