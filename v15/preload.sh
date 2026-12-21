#!/usr/bin/env bash
# Supplemental runs, stored separately. Reuse only the fixed system message
# plus the empty user header. Preload cost and length are in the first row.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-v15/local/preload-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$out"
for name in v15-preload-a v15-preload-b; do
 path="$out/$name.jsonl"
 if [[ -e "$path" ]]; then echo "Already exists: $path" >&2; exit 1; fi
 LAMQ_ENGINE=v15 node v15/bench.mjs "$name" --preload | tee "$path"
done
