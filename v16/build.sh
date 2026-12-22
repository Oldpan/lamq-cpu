#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
CXX=${CXX:-g++}
mkdir -p v16/local
flags=(-std=c++17 -march=native -O3 -mprefer-vector-width=512 -fopenmp -pthread -DLAMQ_V14 -DLAMQ_V15)
out=v16/worker
case ${1:-v16} in
  v16|profile|trace) flags+=(-DLAMQ_V16);;
  base-profile|base-trace) ;;
  *) echo "usage: $0 [v16|profile|base-profile|trace|base-trace]" >&2; exit 1;;
esac
case ${1:-v16} in
  *profile) flags+=(-DLAMQ_PROFILE); out=v16/local/$1;;
  *trace) flags+=(-DLAMQ_TRACE_TARGET); out=v16/local/$1;;
esac
tmp=$(mktemp -d v16/local/build.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
"$CXX" -c -march=native v11/zen4.S -o "$tmp/base.o"
"$CXX" -c -march=native -DPREFILL v11/zen4.S -o "$tmp/prompt.o"
"$CXX" -c -march=native -DXEON_LUT v11/zen4.S -o "$tmp/xeon.o"
"$CXX" -c -march=native -DXEON_LUT -DPREFILL v11/zen4.S -o "$tmp/xeprompt.o"
"$CXX" "${flags[@]}" -fPIC -DDIRECT=1 -DQUAD=1 -ffast-math -c v11/speed.cpp -o "$tmp/speed.o" &
pid=$!
"$CXX" "${flags[@]}" -ffp-contract=off -fno-math-errno -c v13/worker.cpp -o "$tmp/main.o"
wait "$pid"
"$CXX" "${flags[@]}" -ffp-contract=off -fno-math-errno "$tmp"/*.o opt/io.cpp -l:libjson-c.so.5 -lpcre2-8 -lmvec -o "$tmp/app"
mv "$tmp/app" "$out"
