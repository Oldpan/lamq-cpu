#!/usr/bin/env bash
# Four serial processes. Preserve the per-conversation cache for all ten turns.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-v15/local/$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$out"
# Pin base settings for the paired measurement.
unset V14_PAIRS V14_DIRECT V14_OVERLAP V14_DEPTH V14_READER_CPUS V14_PROFILE
export OMP_NUM_THREADS=9 DECODE_THREADS=8 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=200000
export MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=16777216 PIN=1 RESERVE=1 STAGE=1 READERS=2
export ASYNC_HINTS=0 EARLY_DROP=1 HYBRID=1 FLEX=1 V15_SESSIONS=3 V15_PARK_MIB=160
paths=()
for name in v14-a v15-a v15-b v14-b; do
 path="$out/$name.jsonl"
 if [[ -e "$path" ]]; then echo "Result already exists: $path" >&2; exit 1; fi
 paths+=("$path")
 echo "$name" >&2
 LAMQ_ENGINE="${name%-*}" node v15/bench.mjs "$name" | tee "$path"
done
node v15/report.mjs "${paths[@]}"
