#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
CXX=${CXX:-g++}
flags=(-std=c++17 -O3 -march=native -mprefer-vector-width=512 -fopenmp -pthread)
for f in v11/speed.cpp v11/*.h kernel.cpp;do
 if [[ ! -e v11/speed.o || $f -nt v11/speed.o ]];then
  "$CXX" "${flags[@]}" -fPIC -DDIRECT=1 -DQUAD=1 -ffast-math -c v11/speed.cpp -o v11/speed.o.tmp
  mv v11/speed.o.tmp v11/speed.o
  break
 fi
done
"$CXX" -c -march=znver4 v11/zen4.S -o v11/zen4.o
"$CXX" -DPREFILL -c -march=znver4 v11/zen4.S -o v11/prompt.o
if [[ ${1:-} == kernels ]];then exit 0;fi
"$CXX" "${flags[@]}" -ffp-contract=off -fno-math-errno v11/main.cpp v11/speed.o v11/zen4.o v11/prompt.o opt/io.cpp -l:libjson-c.so.5 -lpcre2-8 -lmvec -o v11/lamq.tmp
mv v11/lamq.tmp v11/lamq
"$CXX" -std=c++17 -O2 -march=native v11/text.cpp -l:libjson-c.so.5 -lpcre2-8 -o v11/text
"$CXX" -std=c++17 -O2 v11/compare.cpp -o v11/compare
"$CXX" -std=c++17 -O2 -march=native v11/budget.cpp -l:libjson-c.so.5 -lpcre2-8 -o v11/budget
